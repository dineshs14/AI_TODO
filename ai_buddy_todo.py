import os
import json
import re
import sqlite3
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Any, Tuple
import streamlit as st
import requests
import sounddevice as sd
import soundfile as sf
from audio_helper import record_audio, save_audio, process_audio
from study_plan_generator import generate_study_plan, display_study_plan
from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from dataclasses import dataclass
from enum import Enum
import pytz
from langdetect import detect
import pandas as pd
from langdetect import detect
import pandas as pd

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TaskStatus(Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    DEFERRED = "deferred"

class TaskPriority(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"

@dataclass
class Task:
    id: Optional[int]
    description: str
    status: TaskStatus
    priority: TaskPriority
    due_date: Optional[datetime]
    created_at: datetime
    updated_at: datetime
    category: str
    estimated_duration: Optional[float]  # in hours
    dependencies: List[int]
    tags: List[str]
    notes: str
    ai_metadata: Dict[str, Any]

class OllamaTodoManager:
    def __init__(self, db_path: str = "ollama_todo_manager.db"):
        self.db_path = db_path
        self.setup_database()
        self.setup_ollama_components()
        
    def setup_database(self):
        """Initialize the database schema"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create tasks table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                description TEXT NOT NULL,
                status TEXT NOT NULL,
                priority TEXT NOT NULL,
                due_date TIMESTAMP,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                category TEXT,
                estimated_duration REAL,
                dependencies TEXT,
                tags TEXT,
                notes TEXT,
                ai_metadata TEXT
            )
        ''')
        
        # Create conversations table for context
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_input TEXT,
                ai_response TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                task_id INTEGER,
                FOREIGN KEY (task_id) REFERENCES tasks (id)
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def setup_ollama_components(self):
        """Initialize Ollama models and components"""
        try:
            # Check if Ollama is running
            try:
                response = requests.get("http://localhost:11434/api/tags")
                if response.status_code != 200:
                    st.warning("Ollama is not running. Please start Ollama service.")
            except:
                st.warning("Ollama is not running. Please start Ollama service.")
            
            # Initialize language model - try different models
            self.llm = self._initialize_llm()
            
            # Initialize embeddings
            self.embeddings = OllamaEmbeddings(model="llama2")
            
            # Initialize vector store for semantic search
            self.vectorstore = Chroma(
                embedding_function=self.embeddings,
                persist_directory="./chroma_db"
            )
            
            # Set up prompt templates
            self.setup_prompt_templates()
            
        except Exception as e:
            logger.error(f"Error setting up Ollama components: {e}")
            st.error(f"Failed to initialize Ollama: {e}")
    
    def _initialize_llm(self):
        """Initialize Ollama LLM with fallback models"""
        available_models = []
        try:
            response = requests.get("http://localhost:11434/api/tags")
            if response.status_code == 200:
                available_models = [model['name'] for model in response.json()['models']]
        except:
            pass
        
        # Try preferred models in order
        preferred_models = [
            "llama2", 
            "mistral", 
            "codellama",
            "gemma",
            "phi"
        ]
        
        for model in preferred_models:
            if any(model in available_model for available_model in available_models):
                return Ollama(model=model)
        
        # If no preferred models found, use first available
        if available_models:
            return Ollama(model=available_models[0])
        
        # Fallback to llama2 (will fail if not available)
        return Ollama(model="llama2")
    
    def setup_prompt_templates(self):
        """Define prompt templates for various AI tasks"""
        
        # Task extraction template
        self.task_extraction_template = """
        Analyze the following user input and extract task information. 
        Consider the context of existing tasks if provided.
        
        User Input: {user_input}
        Existing Tasks: {current_tasks}
        
        Extract the following information:
        1. Task description (clear and actionable)
        2. Priority level (low, medium, high, urgent)
        3. Due date/time if mentioned (convert to ISO format if possible)
        4. Category (work, personal, learning, health, shopping, etc.)
        5. Estimated time required if mentioned (in hours)
        6. Any tags or labels
        7. Any dependencies on other tasks
        
        Format your response as a JSON object with the following structure:
        {{
            "tasks": [
                {{
                    "description": "task description",
                    "priority": "priority level",
                    "due_date": "ISO date or null",
                    "category": "category",
                    "estimated_duration": hours or null,
                    "tags": ["tag1", "tag2"],
                    "dependencies": [task_id1, task_id2]
                }}
            ],
            "clarifying_questions": ["question1", "question2"] or []
        }}
        
        If no tasks are found, return an empty tasks array.
        """
        
        # Task prioritization template
        self.prioritization_template = """
        Analyze the following tasks and prioritize them based on:
        1. Urgency and importance (Eisenhower Matrix)
        2. Dependencies between tasks
        3. Estimated time required
        4. Current context: {current_context}
        
        Tasks to prioritize: {tasks}
        
        Return a JSON object with tasks sorted by priority and suggested due dates:
        {{
            "prioritized_tasks": [
                {{
                    "id": task_id,
                    "priority": "new priority",
                    "suggested_due_date": "ISO date or null",
                    "reason": "brief explanation of prioritization"
                }}
            ]
        }}
        """
        
        # Task recommendation template
        self.recommendation_template = """
        Based on the user's completed tasks and current goals, recommend new tasks:
        
        Completed Tasks: {completed_tasks}
        Current Tasks: {current_tasks}
        User Goals: {goals}
        
        Suggest 3-5 new tasks that would help the user progress toward their goals.
        Consider:
        1. Logical next steps from completed tasks
        2. Breaking down larger goals into actionable steps
        3. Balancing different areas (work, personal, health, learning)
        
        Return a JSON object with recommended tasks:
        {{
            "recommended_tasks": [
                {{
                    "description": "task description",
                    "category": "category",
                    "reason": "why this task is recommended"
                }}
            ]
        }}
        """
        
        # Natural language response template
        self.response_template = """
        Based on the user's input and the actions taken, generate a natural language response.
        
        User Input: {user_input}
        Actions Taken: {action_results}
        Conversation History: {conversation_history}
        
        Create a helpful, friendly response that:
        1. Acknowledges the user's input
        2. Summarizes what was done
        3. Asks clarifying questions if needed
        4. Provides suggestions if relevant
        
        Keep the response conversational and concise.
        Response: """
    
    def call_ollama(self, prompt: str, max_retries: int = 3) -> str:
        """Call Ollama with retry logic"""
        for attempt in range(max_retries):
            try:
                response = self.llm(prompt)
                return response.strip()
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1} failed: {e}")
                if attempt == max_retries - 1:
                    raise e
                import time
                time.sleep(1)  # Wait before retry
        return ""
    
    def extract_tasks_from_text(self, user_input: str) -> Tuple[List[Dict], List[str]]:
        """Use Ollama to extract tasks from natural language input"""
        try:
            # Get current tasks for context
            current_tasks = self.get_all_tasks()
            current_tasks_str = json.dumps([{
                "id": task.id,
                "description": task.description,
                "status": task.status.value,
                "priority": task.priority.value,
                "category": task.category
            } for task in current_tasks], default=str)
            
            # Create prompt for task extraction
            prompt = self.task_extraction_template.format(
                user_input=user_input,
                current_tasks=current_tasks_str
            )
            
            # Call Ollama
            result = self.call_ollama(prompt)
            
            # Try to parse JSON response
            try:
                # Extract JSON from response (in case there's additional text)
                json_match = re.search(r'\{.*\}', result, re.DOTALL)
                if json_match:
                    parsed_result = json.loads(json_match.group())
                else:
                    parsed_result = json.loads(result)
                
                tasks = parsed_result.get("tasks", [])
                clarifying_questions = parsed_result.get("clarifying_questions", [])
                
                return tasks, clarifying_questions
            except json.JSONDecodeError:
                logger.warning(f"Failed to parse JSON from Ollama response: {result}")
                # Fallback: try to extract tasks using simpler method
                return self.fallback_task_extraction(user_input), []
            
        except Exception as e:
            logger.error(f"Error extracting tasks: {e}")
            return [], ["I encountered an error processing your request. Could you please rephrase?"]
    
    def fallback_task_extraction(self, user_input: str) -> List[Dict]:
        """Fallback method for task extraction when JSON parsing fails"""
        try:
            # Simple pattern matching as fallback
            tasks = []
            
            # Look for time references
            time_patterns = [
                (r'(by|before|on|until)\s+(\w+\s+\d{1,2}(st|nd|rd|th)?|\d{1,2}/\d{1,2}(/\d{2,4})?)', 'due_date'),
                (r'(in|after)\s+(\d+)\s+(days|weeks|months)', 'relative_date'),
                (r'tomorrow|today|next week|this weekend', 'relative_date')
            ]
            
            # Look for priority indicators
            priority_indicators = {
                'high': ['urgent', 'important', 'critical', 'asap', 'high priority'],
                'medium': ['should', 'need to', 'medium priority'],
                'low': ['when possible', 'low priority', 'optional']
            }
            
            # Extract basic task
            task_desc = user_input
            priority = 'medium'
            due_date = None
            category = 'general'
            
            # Check for priority
            for prio_level, indicators in priority_indicators.items():
                if any(indicator in user_input.lower() for indicator in indicators):
                    priority = prio_level
                    break
            
            # Simple category detection
            category_keywords = {
                'work': ['report', 'meeting', 'project', 'work', 'office', 'business'],
                'personal': ['family', 'friend', 'personal', 'home', 'house'],
                'learning': ['learn', 'study', 'read', 'course', 'tutorial'],
                'health': ['exercise', 'gym', 'doctor', 'health', 'diet'],
                'shopping': ['buy', 'purchase', 'shop', 'order', 'shopping']
            }
            
            for cat, keywords in category_keywords.items():
                if any(keyword in user_input.lower() for keyword in keywords):
                    category = cat
                    break
            
            tasks.append({
                "description": task_desc,
                "priority": priority,
                "due_date": due_date,
                "category": category,
                "estimated_duration": None,
                "tags": [],
                "dependencies": []
            })
            
            return tasks
            
        except Exception as e:
            logger.error(f"Fallback extraction failed: {e}")
            return []
    
    def prioritize_tasks(self, tasks: List[Task]) -> List[Task]:
        """Use Ollama to prioritize tasks based on context"""
        try:
            # Get current context (time, existing tasks, etc.)
            current_context = {
                "current_time": datetime.now().isoformat(),
                "task_count": len(tasks)
            }
            
            # Prepare tasks for prioritization
            tasks_data = [{
                "id": task.id,
                "description": task.description,
                "current_priority": task.priority.value,
                "due_date": task.due_date.isoformat() if task.due_date else None,
                "estimated_duration": task.estimated_duration
            } for task in tasks]
            
            # Create prompt for prioritization
            prompt = self.prioritization_template.format(
                tasks=json.dumps(tasks_data),
                current_context=json.dumps(current_context)
            )
            
            # Call Ollama
            result = self.call_ollama(prompt)
            
            # Parse the result
            try:
                json_match = re.search(r'\{.*\}', result, re.DOTALL)
                if json_match:
                    prioritized_data = json.loads(json_match.group())
                else:
                    prioritized_data = json.loads(result)
                
                prioritized_tasks = prioritized_data.get("prioritized_tasks", [])
                
                # Update tasks with new priorities
                task_dict = {task.id: task for task in tasks}
                for prioritized_task in prioritized_tasks:
                    task_id = prioritized_task.get("id")
                    if task_id in task_dict:
                        task_dict[task_id].priority = TaskPriority(prioritized_task.get("priority", "medium"))
                
                return list(task_dict.values())
                
            except json.JSONDecodeError:
                logger.warning("Failed to parse prioritization JSON, returning original order")
                return tasks
                
        except Exception as e:
            logger.error(f"Error prioritizing tasks: {e}")
            return tasks
    
    def generate_task_recommendations(self) -> List[Dict]:
        """Use Ollama to generate personalized task recommendations"""
        try:
            # Get completed and current tasks
            completed_tasks = self.get_tasks_by_status(TaskStatus.COMPLETED)
            current_tasks = self.get_tasks_by_status(TaskStatus.PENDING)
            
            # Extract goals from task history
            goals = self.extract_goals_from_tasks(completed_tasks + current_tasks)
            
            # Create prompt for recommendations
            prompt = self.recommendation_template.format(
                completed_tasks=json.dumps([{
                    "description": task.description,
                    "category": task.category,
                    "status": task.status.value
                } for task in completed_tasks], default=str),
                current_tasks=json.dumps([{
                    "description": task.description,
                    "category": task.category,
                    "status": task.status.value
                } for task in current_tasks], default=str),
                goals=json.dumps(goals)
            )
            
            # Call Ollama
            result = self.call_ollama(prompt)
            
            # Parse the result
            try:
                json_match = re.search(r'\{.*\}', result, re.DOTALL)
                if json_match:
                    recommendations = json.loads(json_match.group())
                else:
                    recommendations = json.loads(result)
                
                return recommendations.get("recommended_tasks", [])
                
            except json.JSONDecodeError:
                logger.warning("Failed to parse recommendations JSON")
                return []
                
        except Exception as e:
            logger.error(f"Error generating recommendations: {e}")
            return []
    
    def extract_goals_from_tasks(self, tasks: List[Task]) -> List[str]:
        """Extract goals from task history using simple pattern matching"""
        try:
            # Simple implementation - extract categories and patterns
            categories = {}
            for task in tasks:
                if task.category not in categories:
                    categories[task.category] = 0
                categories[task.category] += 1
            
            # Generate goal statements based on categories
            goals = []
            for category, count in categories.items():
                if count >= 3:  # If multiple tasks in this category
                    goals.append(f"Continue progress in {category}")
                elif count >= 1:
                    goals.append(f"Explore more about {category}")
            
            # Add some general goals if we don't have enough
            if len(goals) < 2:
                goals.extend([
                    "Improve productivity and organization",
                    "Balance work and personal life",
                    "Learn new skills and knowledge"
                ])
            
            return goals[:5]  # Return top 5 goals
            
        except Exception as e:
            logger.error(f"Error extracting goals: {e}")
            return ["Improve productivity and task management"]
    
    def generate_natural_response(self, user_input: str, action_results: Dict) -> str:
        """Use Ollama to generate a natural language response"""
        try:
            # Get conversation history
            conversation_history = self.get_recent_conversations(3)
            
            # Create prompt for response generation
            prompt = self.response_template.format(
                user_input=user_input,
                action_results=json.dumps(action_results),
                conversation_history=json.dumps(conversation_history)
            )
            
            # Call Ollama
            response = self.call_ollama(prompt)
            return response
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return "I've processed your request. Is there anything else you'd like to add?"
    
    def process_user_input(self, user_input: str) -> Dict:
        """Main method to process user input and return results"""
        try:
            # Extract tasks from user input
            extracted_tasks, clarifying_questions = self.extract_tasks_from_text(user_input)
            
            action_results = {
                "tasks_added": [],
                "tasks_updated": [],
                "clarifying_questions": clarifying_questions
            }
            
            # If we have clarifying questions, return early
            if clarifying_questions:
                response = self.generate_natural_response(user_input, action_results)
                return {
                    "response": response,
                    "actions": action_results
                }
            
            # Process extracted tasks
            for task_data in extracted_tasks:
                # Create or update task
                task = self.create_or_update_task(task_data)
                if task.id is None:  # New task
                    action_results["tasks_added"].append(task)
                else:  # Updated task
                    action_results["tasks_updated"].append(task)
            
            # Generate natural language response
            response = self.generate_natural_response(user_input, action_results)
            
            return {
                "response": response,
                "actions": action_results
            }
            
        except Exception as e:
            logger.error(f"Error processing user input: {e}")
            return {
                "response": "I encountered an error processing your request. Please try again.",
                "actions": {}
            }
    
    def create_or_update_task(self, task_data: Dict) -> Task:
        """Create or update a task in the database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            # Check if this is an update to an existing task
            existing_task = self.find_similar_task(task_data["description"])
            
            if existing_task:
                # Update existing task
                cursor.execute('''
                    UPDATE tasks SET
                    description = ?, priority = ?, due_date = ?, category = ?,
                    estimated_duration = ?, tags = ?, notes = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                ''', (
                    task_data["description"],
                    task_data.get("priority", "medium"),
                    task_data.get("due_date"),
                    task_data.get("category", "general"),
                    task_data.get("estimated_duration"),
                    json.dumps(task_data.get("tags", [])),
                    task_data.get("notes", ""),
                    existing_task.id
                ))
                
                task_id = existing_task.id
            else:
                # Create new task
                cursor.execute('''
                    INSERT INTO tasks 
                    (description, status, priority, due_date, category, estimated_duration, tags, notes, ai_metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    task_data["description"],
                    TaskStatus.PENDING.value,
                    task_data.get("priority", "medium"),
                    task_data.get("due_date"),
                    task_data.get("category", "general"),
                    task_data.get("estimated_duration"),
                    json.dumps(task_data.get("tags", [])),
                    task_data.get("notes", ""),
                    json.dumps({"created_by_ai": True})
                ))
                
                task_id = cursor.lastrowid
            
            conn.commit()
            
            # Return the complete task object
            return self.get_task_by_id(task_id)
            
        finally:
            conn.close()
    
    def find_similar_task(self, description: str) -> Optional[Task]:
        """Find similar existing tasks using semantic similarity"""
        try:
            # Get all tasks
            all_tasks = self.get_all_tasks()
            
            if not all_tasks:
                return None
            
            # Simple text similarity as fallback (since embeddings might not work well with all Ollama models)
            description_lower = description.lower()
            
            for task in all_tasks:
                task_desc_lower = task.description.lower()
                
                # Check for exact match or significant overlap
                if (description_lower == task_desc_lower or 
                    description_lower in task_desc_lower or 
                    task_desc_lower in description_lower):
                    return task
                
                # Check for significant word overlap
                desc_words = set(description_lower.split())
                task_words = set(task_desc_lower.split())
                overlap = desc_words.intersection(task_words)
                
                if len(overlap) >= min(3, len(desc_words), len(task_words)):
                    return task
            
            return None
            
        except Exception as e:
            logger.error(f"Error finding similar task: {e}")
            return None
    
    def get_all_tasks(self) -> List[Task]:
        """Retrieve all tasks from the database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM tasks ORDER BY created_at DESC')
        rows = cursor.fetchall()
        
        tasks = []
        for row in rows:
            tasks.append(self._row_to_task(row))
        
        conn.close()
        return tasks
    
    def get_tasks_by_status(self, status: TaskStatus) -> List[Task]:
        """Retrieve tasks by status"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM tasks WHERE status = ? ORDER BY created_at DESC', (status.value,))
        rows = cursor.fetchall()
        
        tasks = []
        for row in rows:
            tasks.append(self._row_to_task(row))
        
        conn.close()
        return tasks
    
    def get_task_by_id(self, task_id: int) -> Optional[Task]:
        """Retrieve a task by its ID"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM tasks WHERE id = ?', (task_id,))
        row = cursor.fetchone()
        
        if row:
            task = self._row_to_task(row)
            conn.close()
            return task
        
        conn.close()
        return None
    
    def _row_to_task(self, row) -> Task:
        """Convert a database row to a Task object"""
        return Task(
            id=row[0],
            description=row[1],
            status=TaskStatus(row[2]),
            priority=TaskPriority(row[3]),
            due_date=datetime.fromisoformat(row[4]) if row[4] else None,
            created_at=datetime.fromisoformat(row[5]),
            updated_at=datetime.fromisoformat(row[6]),
            category=row[7],
            estimated_duration=row[8],
            dependencies=json.loads(row[9]) if row[9] else [],
            tags=json.loads(row[10]) if row[10] else [],
            notes=row[11],
            ai_metadata=json.loads(row[12]) if row[12] else {}
        )
    
    def get_recent_conversations(self, limit: int = 10) -> List[Dict]:
        """Retrieve recent conversations for context"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT user_input, ai_response, timestamp, task_id 
            FROM conversations 
            ORDER BY timestamp DESC 
            LIMIT ?
        ''', (limit,))
        
        rows = cursor.fetchall()
        conversations = []
        
        for row in rows:
            conversations.append({
                "user_input": row[0],
                "ai_response": row[1],
                "timestamp": row[2],
                "task_id": row[3]
            })
        
        conn.close()
        return conversations
    
    def save_conversation(self, user_input: str, ai_response: str, task_id: Optional[int] = None):
        """Save a conversation to the database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO conversations (user_input, ai_response, task_id)
            VALUES (?, ?, ?)
        ''', (user_input, ai_response, task_id))
        
        conn.commit()
        conn.close()

# Streamlit UI
def main():
    st.set_page_config(
        page_title="Ollama-Powered Task Manager",
        page_icon="✅",
        layout="wide"
    )
    
    st.title("Ollama-Powered Task Manager")
    st.markdown("""
    Welcome to your local AI task management assistant! 
    Using Ollama models for completely local processing - no API keys required.
    
    *Developed by Dinesh S* 🚀
    """)
    
    # Initialize session state
    if 'recording' not in st.session_state:
        st.session_state.recording = False
    if 'audio_file' not in st.session_state:
        st.session_state.audio_file = None
    if 'study_plan' not in st.session_state:
        st.session_state.study_plan = None
    
    # Initialize the Ollama todo manager
    if "todo_manager" not in st.session_state:
        try:
            st.session_state.todo_manager = OllamaTodoManager()
            st.success("Ollama Task Manager initialized!")
        except Exception as e:
            st.error(f"Failed to initialize Ollama components: {e}")
            st.info("Make sure Ollama is running on your system. Download from: https://ollama.ai/")
            return
    
    # Sidebar for actions and stats
    with st.sidebar:
        st.header("Dashboard")
        
        # Quick Stats
        st.subheader("📊 Quick Stats")
        all_tasks = st.session_state.todo_manager.get_all_tasks()
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Active Tasks", len([t for t in all_tasks if t.status == TaskStatus.PENDING]))
        with col2:
            st.metric("Completed", len([t for t in all_tasks if t.status == TaskStatus.COMPLETED]))
        
        # Action Buttons
        st.header("Actions")
        
        if st.button("🔄 Refresh"):
            st.rerun()
        
        if st.button("🔍 Search Tasks"):
            st.session_state.show_search = True
            
        if st.button("🤖 Get Recommendations"):
            with st.spinner("Generating personalized recommendations..."):
                recommendations = st.session_state.todo_manager.generate_task_recommendations()
                
                if recommendations:
                    st.subheader("Recommended Tasks")
                    for rec in recommendations:
                        st.info(f"{rec['description']} ({rec['category']})")
                        st.caption(f"Reason: {rec['reason']}")
                else:
                    st.info("No recommendations available yet. Add more tasks to get personalized suggestions.")
        
        st.divider()
        st.subheader("Task Filters")
        
        status_filter = st.selectbox(
            "Filter by Status",
            ["All", "Pending", "In Progress", "Completed", "Deferred"]
        )
        
        priority_filter = st.selectbox(
            "Filter by Priority",
            ["All", "Low", "Medium", "High", "Urgent"]
        )
    
    # Create tabs for different functionalities
    todo_tab, plan_tab, docs_tab, projects_tab, analytics_tab, settings_tab = st.tabs([
        "📝 Todo Manager",
        "📚 Learning Plans",
        "📄 Document Assistant",
        "🚀 Projects",
        "📊 Analytics",
        "⚙️ Settings"
    ])
    
    # Todo Manager Tab
    # Projects Tab
    with projects_tab:
        st.header("🚀 Project Management")
        
        # Project Creation
        with st.expander("Create New Project", expanded=True):
            project_name = st.text_input("Project Name")
            project_desc = st.text_area("Description")
            project_deadline = st.date_input("Deadline")
            project_members = st.multiselect("Team Members", ["You", "Member 1", "Member 2"])
            
            col1, col2 = st.columns(2)
            with col1:
                project_status = st.selectbox("Status", ["Planning", "In Progress", "Review", "Completed"])
            with col2:
                project_priority = st.selectbox("Priority", ["Low", "Medium", "High", "Critical"])
                
            if st.button("Create Project"):
                st.success("Project created successfully!")
        
        # Project List
        st.subheader("Your Projects")
        project_filter = st.multiselect("Filter by Status", ["Planning", "In Progress", "Review", "Completed"])
        
        # Sample Project Card
        with st.container():
            col1, col2, col3 = st.columns([2,1,1])
            with col1:
                st.markdown("### Spring Boot Learning Project")
                st.progress(65)
            with col2:
                st.markdown("**Status:** In Progress")
                st.markdown("**Due:** 2023-10-01")
            with col3:
                st.button("Edit", key="edit_proj1")
                st.button("Delete", key="del_proj1")
    
    # Analytics Tab
    with analytics_tab:
        st.header("📊 Performance Analytics")
        
        # Time Period Selection
        col1, col2 = st.columns(2)
        with col1:
            period = st.selectbox("Time Period", ["Last Week", "Last Month", "Last 3 Months", "Custom"])
        with col2:
            if period == "Custom":
                date_range = st.date_input("Select Range", [])
        
        # Task Completion Metrics
        st.subheader("Task Completion Rate")
        completion_data = {
            "Completed": 75,
            "In Progress": 15,
            "Pending": 10
        }
        st.progress(completion_data["Completed"]/100)
        
        # Category Distribution
        st.subheader("Tasks by Category")
        category_data = {
            "Work": 40,
            "Learning": 30,
            "Personal": 20,
            "Other": 10
        }
        st.bar_chart(category_data)
        
        # Time Management
        st.subheader("Time Spent per Category")
        time_data = {
            "Work": [8, 6, 7, 8, 6],
            "Learning": [2, 3, 2, 4, 3],
            "Personal": [1, 2, 1, 1, 2]
        }
        st.line_chart(time_data)
        
    # Settings Tab
    with settings_tab:
        st.header("⚙️ Settings")
        
        # Notification Settings
        st.subheader("Notifications")
        st.checkbox("Email Notifications", value=True)
        st.checkbox("Desktop Notifications", value=True)
        st.checkbox("Due Date Reminders", value=True)
        
        # Theme Settings
        st.subheader("Appearance")
        st.selectbox("Theme", ["Light", "Dark", "System"])
        st.selectbox("Color Scheme", ["Blue", "Green", "Purple", "Custom"])
        
        # Data Management
        st.subheader("Data Management")
        col1, col2 = st.columns(2)
        with col1:
            st.button("Export All Data")
        with col2:
            st.button("Import Data")
        
        st.button("Clear All Data", type="secondary")
        
        # Advanced Settings
        st.subheader("Advanced Settings")
        st.number_input("Default Task Duration (hours)", value=1.0)
        st.selectbox("Default Priority", ["Low", "Medium", "High"])
        st.text_input("Custom Categories (comma-separated)")
        
    with todo_tab:
        # Create columns for task management
        task_col1, task_col2 = st.columns([1, 2])
        
        # Advanced Task Management
        with task_col1:
            st.header("Task Management")
            
            # Task Categories
            categories = ["Work", "Learning", "Personal", "Health", "Shopping", "Other"]
            selected_category = st.selectbox("Category", categories)
            
            # Priority Selection
            priority = st.select_slider(
                "Priority",
                options=["Low", "Medium", "High", "Urgent"],
                value="Medium"
            )
            
            # Due Date
            due_date = st.date_input("Due Date")
            due_time = st.time_input("Due Time")
            
            # Tags
            tags = st.text_input("Tags (comma-separated)")
            
            # Estimated Duration
            duration = st.number_input("Estimated Hours", min_value=0.5, step=0.5)
            
            # Dependencies
            if all_tasks:
                dependencies = st.multiselect(
                    "Dependencies",
                    options=[t.description for t in all_tasks],
                    format_func=lambda x: f"Task: {x[:30]}..."
                )
        st.header("Add New Task")
        
        # Audio Recording Section
        st.subheader("Voice Input")
        if st.button("🎤 Record Task" if not st.session_state.recording else "⏹️ Stop Recording"):
            if not st.session_state.recording:
                st.session_state.recording = True
                recording, samplerate = record_audio()
                if recording is not None:
                    filename = save_audio(recording, samplerate)
                    if filename:
                        st.session_state.audio_file = filename
                        st.success("Recording saved!")
                st.session_state.recording = False
        
        # Process recorded audio
        if st.session_state.audio_file:
            text = process_audio(st.session_state.audio_file)
            if text:
                st.write("📝 Transcribed:", text)
                if st.button("Add as Task"):
                    result = st.session_state.todo_manager.process_user_input(text)
                    st.success(result["response"])
                    # Generate study plan if it's a learning task
                    if "study" in text.lower() or "learn" in text.lower():
                        st.session_state.study_plan = generate_study_plan(text)
                        
        # Show study plan if available
        if st.session_state.study_plan:
            st.subheader("Your Personalized Study Plan")
            display_study_plan(st.session_state.study_plan)
        st.subheader("Or upload your task audio (.wav)")
        # Replace the audio recording section with file upload
        st.subheader("Or upload your task audio (.wav)")
        audio_file = st.file_uploader("Upload audio file", type=["wav"])
        audio_text = ""
        detected_lang = ""
        if audio_file is not None:
            try:
                import speech_recognition as sr
                recognizer = sr.Recognizer()
                with sr.AudioFile(audio_file) as source:
                    audio = recognizer.record(source)
                raw_text = recognizer.recognize_google(audio, show_all=True)
                if raw_text and 'alternative' in raw_text:
                    audio_text = raw_text['alternative'][0]['transcript']
                    detected_lang = detect(audio_text)
                    st.info(f"Transcribed: {audio_text}")
                    st.info(f"Detected language: {detected_lang}")
                else:
                    st.warning("Could not transcribe audio.")
            except Exception as e:
                st.error(f"Audio transcription failed: {e}")
        # Excel import/export
        st.subheader("Excel Integration")
        excel_file = st.file_uploader("Import tasks from Excel", type=["xlsx"])
        imported_tasks = []
        if excel_file:
            try:
                df = pd.read_excel(excel_file)
                for _, row in df.iterrows():
                    task_data = {
                        "description": row.get("Description", ""),
                        "priority": row.get("Priority", "medium"),
                        "due_date": row.get("Due Date", None),
                        "category": row.get("Category", "general"),
                        "estimated_duration": row.get("Estimated Duration", None),
                        "tags": row.get("Tags", []),
                        "dependencies": row.get("Dependencies", [])
                    }
                    task = st.session_state.todo_manager.create_or_update_task(task_data)
                    imported_tasks.append(task)
                st.success(f"Imported {len(imported_tasks)} tasks from Excel.")
            except Exception as e:
                st.error(f"Excel import failed: {e}")
        # Ensure unique form keys
        with st.form("task_form_audio"):
            task_input = st.text_area(
                "Describe your task in natural language:",
                value=audio_text if audio_text else "",
                placeholder="e.g., I need to finish the quarterly report by Friday, it's high priority",
                height=100
            )
            submitted = st.form_submit_button("Add Task")
            if submitted and task_input:
                with st.spinner("Processing your task with Ollama..."):
                    result = st.session_state.todo_manager.process_user_input(task_input)
                    st.session_state.todo_manager.save_conversation(
                        task_input, 
                        result["response"]
                    )
                    st.success(result["response"])
                    if result["actions"].get("clarifying_questions"):
                        st.warning("Clarification needed:")
                        for question in result["actions"]["clarifying_questions"]:
                            st.write(f"• {question}")
    
    with task_col2:
        st.header("Your Tasks & Progress")
        all_tasks = st.session_state.todo_manager.get_all_tasks()
        # Apply filters
        if status_filter != "All":
            all_tasks = [t for t in all_tasks if t.status.value == status_filter.lower().replace(" ", "_")]
        if priority_filter != "All":
            all_tasks = [t for t in all_tasks if t.priority.value == priority_filter.lower()]
        if not all_tasks:
            st.info("No tasks found. Add a task to get started!")
        else:
            # Replace the existing task display logic with a table
            st.subheader("Your To-Do List")
            # Create a DataFrame for tasks
            task_data = [{
                "ID": task.id,
                "Description": task.description,
                "Status": task.status.value,
                "Priority": task.priority.value,
                "Due Date": task.due_date.strftime('%Y-%m-%d %H:%M') if task.due_date else "",
                "Category": task.category,
                "Estimated Duration": task.estimated_duration,
                "Tags": ', '.join(task.tags) if task.tags else "",
                "Notes": task.notes
            } for task in all_tasks]

            # Display the tasks in a table
            st.table(task_data)
        # Add a feature to generate a personalized plan with time periods and best routes
        st.divider()
        st.header("Personalized Plan")
        st.markdown("""
        Generate a structured plan based on your tasks, with suggested time slots and priorities.
        """)
        
        # Function to generate a detailed plan
def generate_personalized_plan(tasks):
    """Generate a structured, AI-personalized plan based on tasks."""
    plan = []
    current_day = 1
    current_date = datetime.now()

    # Group tasks by category
    categorized_tasks = {}
    for task in tasks:
        if task.category not in categorized_tasks:
            categorized_tasks[task.category] = []
        categorized_tasks[task.category].append(task)

    # Generate detailed plan for each category
    for category, category_tasks in categorized_tasks.items():
        # Sort tasks by priority
        category_tasks.sort(key=lambda x: x.priority.value)
        
        for task in category_tasks:
            # Break down the task into subtasks based on category
            subtasks = []
            
            # Learning/Study tasks
            if any(word in task.description.lower() for word in ["learn", "study", "course", "training"]):
                topic = task.description.lower()
                if "programming" in topic or "coding" in topic or "development" in topic:
                    subtasks = [
                        "Setup development environment",
                        "Learn fundamentals and concepts",
                        "Practice with basic examples",
                        "Work on small projects",
                        "Build a portfolio project",
                        "Review and testing"
                    ]
                elif "language" in topic or "english" in topic or "spanish" in topic:
                    subtasks = [
                        "Vocabulary basics",
                        "Grammar fundamentals",
                        "Practice speaking",
                        "Reading comprehension",
                        "Writing exercises",
                        "Real-world conversation practice"
                    ]
                elif "math" in topic or "mathematics" in topic:
                    subtasks = [
                        "Review basic concepts",
                        "Study formulas and theory",
                        "Practice problem-solving",
                        "Work on complex problems",
                        "Real-world applications",
                        "Mock tests and evaluation"
                    ]
                else:
                    subtasks = [
                        "Research and gather resources",
                        "Study core concepts",
                        "Practical exercises",
                        "Project implementation",
                        "Review and assessment"
                    ]
            
            # Project/Work tasks
            elif any(word in task.description.lower() for word in ["project", "develop", "create", "build"]):
                subtasks = [
                    "Requirements gathering",
                    "Design and planning",
                    "Development phase 1",
                    "Development phase 2",
                    "Testing and QA",
                    "Documentation and delivery"
                ]
            
            # Writing tasks
            elif any(word in task.description.lower() for word in ["write", "document", "report", "article"]):
                subtasks = [
                    "Research and outline",
                    "Draft first version",
                    "Content development",
                    "Review and editing",
                    "Final formatting",
                    "Proofreading and submission"
                ]
            
            # Personal/Health tasks
            elif any(word in task.category.lower() for word in ["health", "personal", "fitness"]):
                subtasks = [
                    "Set specific goals",
                    "Create action plan",
                    "Track progress",
                    "Evaluate results",
                    "Adjust and improve"
                ]
            
            else:
                # Default subtasks
                subtasks = [
                    "Planning and preparation",
                    "Initial implementation",
                    "Progress review",
                    "Adjustments and improvements",
                    "Final completion and review"
                ]

            # Create plan entries for each subtask
            for subtask in subtasks:
                task_data = {
                    "Day": f"Day {current_day}",
                    "Date": current_date.strftime('%Y-%m-%d'),
                    "Category": task.category,
                    "Main Task": task.description,
                    "Subtask": subtask,
                    "Priority": task.priority.value,
                    "Morning": "9:00 AM - 12:00 PM",
                    "Afternoon": "2:00 PM - 5:00 PM",
                    "Estimated Hours": "3-4 hours"
                }
                plan.append(task_data)
                
                # Increment day and date
                current_day += 1
                current_date += timedelta(days=1)

    return plan

# Generate AI-Personalized Plan button
if st.button("Generate AI-Personalized Plan"):
    all_tasks = st.session_state.todo_manager.get_all_tasks()
    if not all_tasks:
        st.info("No tasks available to generate a plan.")
    else:
        plan = generate_personalized_plan(all_tasks)
        st.subheader("Your AI-Personalized Plan")
        st.table(plan)

if __name__ == "__main__":
    main()