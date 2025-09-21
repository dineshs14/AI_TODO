from typing import Dict, List
import streamlit as st

class LearningPathGenerator:
    def __init__(self):
        self.learning_paths = {
            "Spring Boot": self.spring_boot_path,
            "Java": self.java_path,
            "Web Development": self.web_development_path,
            "Database": self.database_path,
            "Python": self.python_path,
            "Machine Learning": self.ml_path
        }
    
    def generate_plan(self, topic: str, duration: str, experience: str, hours_per_day: int, include_projects: bool) -> Dict:
        if topic in self.learning_paths:
            return self.learning_paths[topic](duration, experience, hours_per_day, include_projects)
        return self.custom_path(topic, duration, experience, hours_per_day, include_projects)
    
    def spring_boot_path(self, duration, experience, hours_per_day, include_projects):
        modules = {
            "Fundamentals": {
                "topics": [
                    "Spring Framework Overview",
                    "Spring Boot Basics",
                    "Project Structure & Configuration",
                    "Dependency Injection & IoC",
                    "Properties & YAML Configuration"
                ],
                "projects": ["Basic Spring Boot Application", "Configuration Demo"]
            },
            "Web Development": {
                "topics": [
                    "RESTful Web Services",
                    "Controllers & RequestMapping",
                    "Response Handling",
                    "Exception Handling",
                    "Validation"
                ],
                "projects": ["REST API Development", "CRUD Application"]
            },
            "Data Access": {
                "topics": [
                    "JPA & Hibernate",
                    "Entity Relationships",
                    "Spring Data JPA",
                    "Transaction Management",
                    "Query Methods"
                ],
                "projects": ["Database Integration Project"]
            },
            "Security": {
                "topics": [
                    "Spring Security Setup",
                    "Authentication",
                    "Authorization",
                    "JWT Implementation",
                    "OAuth2"
                ],
                "projects": ["Secure REST API"]
            },
            "Advanced Topics": {
                "topics": [
                    "Microservices",
                    "Spring Cloud",
                    "Testing",
                    "Monitoring",
                    "Deployment"
                ],
                "projects": ["Microservices Application"]
            }
        }
        
        return self._adjust_plan(modules, duration, experience, hours_per_day, include_projects)
    
    def java_path(self, duration, experience, hours_per_day, include_projects):
        modules = {
            "Core Java": {
                "topics": [
                    "Java Basics & Setup",
                    "OOP Concepts",
                    "Collections Framework",
                    "Exception Handling",
                    "File I/O"
                ],
                "projects": ["Console Application"]
            },
            "Advanced Java": {
                "topics": [
                    "Multithreading",
                    "Generics",
                    "Lambda Expressions",
                    "Stream API",
                    "Optional Class"
                ],
                "projects": ["Multi-threaded Application"]
            }
        }
        return self._adjust_plan(modules, duration, experience, hours_per_day, include_projects)
    
    def web_development_path(self, duration, experience, hours_per_day, include_projects):
        modules = {
            "Frontend": {
                "topics": [
                    "HTML5 & CSS3",
                    "JavaScript",
                    "React/Angular",
                    "Responsive Design",
                    "State Management"
                ],
                "projects": ["Portfolio Website"]
            },
            "Backend": {
                "topics": [
                    "Server-side Programming",
                    "REST APIs",
                    "Database Integration",
                    "Authentication",
                    "Deployment"
                ],
                "projects": ["Full-stack Web Application"]
            }
        }
        return self._adjust_plan(modules, duration, experience, hours_per_day, include_projects)
    
    def database_path(self, duration, experience, hours_per_day, include_projects):
        modules = {
            "Fundamentals": {
                "topics": [
                    "Database Design",
                    "SQL Basics",
                    "Normalization",
                    "Indexing",
                    "Transactions"
                ],
                "projects": ["Database Design Project"]
            },
            "Advanced": {
                "topics": [
                    "Performance Tuning",
                    "Security",
                    "Backup & Recovery",
                    "Replication",
                    "NoSQL Databases"
                ],
                "projects": ["Database Migration Project"]
            }
        }
        return self._adjust_plan(modules, duration, experience, hours_per_day, include_projects)
    
    def python_path(self, duration, experience, hours_per_day, include_projects):
        modules = {
            "Python Basics": {
                "topics": [
                    "Python Installation & Setup",
                    "Data Types & Variables",
                    "Control Flow",
                    "Functions",
                    "OOP in Python"
                ],
                "projects": ["Command-line Tool"]
            },
            "Advanced Python": {
                "topics": [
                    "Decorators",
                    "Generators",
                    "Context Managers",
                    "Async Programming",
                    "Testing"
                ],
                "projects": ["API Development"]
            }
        }
        return self._adjust_plan(modules, duration, experience, hours_per_day, include_projects)
    
    def ml_path(self, duration, experience, hours_per_day, include_projects):
        modules = {
            "ML Fundamentals": {
                "topics": [
                    "Mathematics & Statistics",
                    "Data Preprocessing",
                    "Model Training",
                    "Evaluation Metrics",
                    "Feature Engineering"
                ],
                "projects": ["Classification Project"]
            },
            "Advanced ML": {
                "topics": [
                    "Deep Learning",
                    "Neural Networks",
                    "Computer Vision",
                    "NLP",
                    "Model Deployment"
                ],
                "projects": ["Deep Learning Project"]
            }
        }
        return self._adjust_plan(modules, duration, experience, hours_per_day, include_projects)
    
    def custom_path(self, topic, duration, experience, hours_per_day, include_projects):
        # Generate a custom learning path based on the topic
        return {
            "Custom Path": {
                "topics": [
                    f"{topic} Fundamentals",
                    f"{topic} Best Practices",
                    f"{topic} Advanced Concepts",
                    f"{topic} Tools and Technologies",
                    f"{topic} Industry Applications"
                ],
                "projects": [f"{topic} Implementation Project"] if include_projects else []
            }
        }
    
    def _adjust_plan(self, modules: Dict, duration: str, experience: str, hours_per_day: int, include_projects: bool) -> Dict:
        # Adjust the learning path based on experience level
        if experience == "Beginner":
            # Add more basic topics and reduce advanced ones
            pass
        elif experience == "Advanced":
            # Add more advanced topics
            pass
        
        # Adjust content based on available hours per day
        # Remove projects if not needed
        if not include_projects:
            for module in modules.values():
                module.pop("projects", None)
        
        return modules
