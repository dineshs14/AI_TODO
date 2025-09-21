import streamlit as st
from datetime import datetime, timedelta
import pandas as pd

def generate_study_plan(task_description):
    """Generate a detailed study plan based on the task description"""
    plan = []
    current_date = datetime.now()
    
    if "spring boot" in task_description.lower():
        modules = [
            {
                "title": "Environment Setup",
                "activities": [
                    "Install Java Development Kit (JDK)",
                    "Setup IDE (IntelliJ/Eclipse)",
                    "Install Maven/Gradle",
                    "Configure Spring Boot"
                ],
                "duration": "2 hours",
                "time_slot": "9:00 AM - 11:00 AM"
            },
            {
                "title": "Spring Boot Fundamentals",
                "activities": [
                    "Learn Spring Boot basics",
                    "Understand project structure",
                    "Study Spring annotations",
                    "Configure application properties"
                ],
                "duration": "3 hours",
                "time_slot": "2:00 PM - 5:00 PM"
            },
            {
                "title": "REST API Development",
                "activities": [
                    "Create REST controllers",
                    "Handle HTTP methods",
                    "Implement request mapping",
                    "Response handling"
                ],
                "duration": "4 hours",
                "time_slot": "9:00 AM - 1:00 PM"
            },
            {
                "title": "Database Integration",
                "activities": [
                    "Setup JPA/Hibernate",
                    "Create entities",
                    "Implement repositories",
                    "Database operations"
                ],
                "duration": "4 hours",
                "time_slot": "2:00 PM - 6:00 PM"
            },
            {
                "title": "Security Implementation",
                "activities": [
                    "Spring Security setup",
                    "Authentication",
                    "Authorization",
                    "JWT implementation"
                ],
                "duration": "3 hours",
                "time_slot": "9:00 AM - 12:00 PM"
            }
        ]
        
        for i, module in enumerate(modules):
            day_plan = {
                "Day": f"Day {i+1}",
                "Date": (current_date + timedelta(days=i)).strftime('%Y-%m-%d'),
                "Module": module["title"],
                "Activities": module["activities"],
                "Duration": module["duration"],
                "Time": module["time_slot"]
            }
            plan.append(day_plan)
    
    return plan

def display_study_plan(plan):
    """Display the study plan in a structured format"""
    for day in plan:
        st.write(f"### {day['Day']} - {day['Date']}")
        st.write(f"**Module**: {day['Module']}")
        st.write(f"**Time**: {day['Time']}")
        st.write(f"**Duration**: {day['Duration']}")
        st.write("**Activities**:")
        for activity in day['Activities']:
            st.write(f"- {activity}")
        st.write("---")
