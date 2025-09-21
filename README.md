# 🎯 AI Buddy RAG for Smart To-Do Manager

**A personalized to-do manager with AI reasoning + retrieval using 100% open-source stack**

## 🚀 Features

- **Smart Task Capture**: Add tasks and get AI clarifications instantly
- **AI Buddy Intelligence**: Asks clarifying questions based on task type
- **RAG Integration**: Retrieves relevant info from uploaded documents and free web resources
- **Resource Discovery**: Automatically finds Wikipedia, arXiv papers, GitHub resources
- **Excel Export**: Full data export functionality
- **Local AI**: Uses Ollama for complete privacy and offline capability

## 🛠️ Tech Stack (100% Open Source)

- **AI/LLM**: Ollama (Llama2, Mistral, CodeLlama)
- **Vector Database**: ChromaDB
- **Framework**: LangChain
- **UI**: Streamlit
- **Database**: SQLite
- **Document Processing**: PyPDF2, LangChain loaders
- **Data Export**: Pandas, OpenPyXL

## 📦 Installation & Setup

### 1. Install Ollama (AI Engine)

```bash
# Linux/macOS
curl -fsSL https://ollama.ai/install.sh | sh

# Windows: Download from https://ollama.ai/

# Pull required model
ollama pull llama2
# or
ollama pull mistral
```

### 2. Clone & Setup Project

```bash
git clone https://github.com/yourusername/ai-buddy-rag-todo
cd ai-buddy-rag-todo

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/macOS
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### 3. Run the Application

```bash
streamlit run ai_buddy_todo.py
```

## 📁 Project Structure

```
ai-buddy-rag-todo/
├── ai_buddy_todo.py          # Main application
├── requirements.txt          # Dependencies
├── README.md                 # This file
├── setup.py                  # Package setup
├── .gitignore               # Git ignore file
├── LICENSE                  # MIT License
├── data/
│   ├── ai_buddy_todo.db     # SQLite database (auto-created)
│   └── uploads/             # Uploaded documents
├── chroma_db/               # Vector database (auto-created)
├── exports/                 # Excel exports
├── docs/
│   ├── API.md              # API documentation
│   ├── CONTRIBUTING.md     # Contribution guidelines
│   └── examples/           # Usage examples
└── tests/
    ├── test_ai_buddy.py    # Unit tests
    └── test_rag.py         # RAG tests
```

## 🎮 Usage Examples

### 1. Simple Task
**Input**: "Buy a book"
**AI Response**: 
- "Which genre do you prefer?"
- "Do you want fiction or non-fiction?"
- **Resources**: Wikipedia book lists, free e-book sites
- **Suggestions**: Compare prices, read reviews, check library

### 2. Learning Task
**Input**: "Learn Python DSA"
**AI Response**:
- "What's your current Python level?"
- "Do you prefer video or text resources?"
- **Resources**: GeeksforGeeks, arXiv algorithms papers, GitHub repositories
- **Suggestions**: Start with basics, practice coding, join communities

### 3. Interview Prep
**Input**: "Prepare for interview"
**AI Response**:
- "What type of role/industry?"
- "Technical or behavioral questions?"
- **Resources**: Interview question banks, company research
- **Suggestions**: Mock interviews, research company, prepare examples

## 🔧 Configuration

### Changing AI Model

Edit the `setup_rag()` method in `ai_buddy_todo.py`:

```python
# Options: llama2, mistral, codellama, neural-chat
self.llm = Ollama(model="mistral")  # Change here
self.embeddings = OllamaEmbeddings(model="mistral")  # And here
```

### Customizing Resource Sources

Modify the `search_free_resources()` method to add new sources:

```python
# Add new resource types
if "finance" in task.lower():
    # Add financial data sources
    resources.append({...})
```

## 📊 Data Export Format

Tasks are exported to Excel with these columns:

| Column | Description |
|--------|-------------|
| ID | Unique task identifier |
| Task | Original task description |
| Category | AI-detected or user-set category |
| Clarifications | AI clarifying questions |
| AI Suggestions | AI-generated action steps |
| Resource Links | Found resources (JSON format) |
| Status | Pending/In Progress/Completed/Cancelled |
| Created At | Task creation timestamp |
| Updated At | Last modification timestamp |

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

## 📋 Requirements.txt

```txt
streamlit>=1.28.0
pandas>=1.5.0
chromadb>=0.4.0
langchain>=0.0.350
langchain-community>=0.0.10
ollama>=0.1.0
wikipedia>=1.4.0
arxiv>=1.4.0
PyPDF2>=3.0.0
openpyxl>=3.1.0
requests>=2.31.0
```

## 🐳 Docker Support (Optional)

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY . .

RUN pip install -r requirements.txt

EXPOSE 8501

CMD ["streamlit", "run", "ai_buddy_todo.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

## 🔒 Privacy & Security

- **100% Local**: All AI processing happens locally via Ollama
- **No API Keys**: No external AI service dependencies
- **Data Ownership**: Your data stays on your machine
- **Offline Capable**: Works without internet (after initial setup)

## 🚀 Deployment Options

1. **Local Development**: `streamlit run ai_buddy_todo.py`
2. **Docker**: `docker build -t ai-buddy-todo . && docker run -p 8501:8501 ai-buddy-todo`
3. **Streamlit Cloud**: Deploy directly from GitHub
4. **Self-hosted**: Any VPS with Python support

## 📝 License

MIT License - feel free to use, modify, and distribute!

## 🎯 Future Roadmap

- [ ] Mobile app (React Native)
- [ ] Voice input/output
- [ ] Team collaboration features
- [ ] Advanced analytics dashboard
- [ ] Custom AI model training
- [ ] API for third-party integrations
- [ ] Calendar/schedule integration
- [ ] Smart notifications

## 🤖 AI Model Recommendations

- **Llama2 (7B)**: Best balance of speed/quality, good for most tasks
- **Mistral (7B)**: Faster inference, good for real-time suggestions
- **CodeLlama (7B)**: Best for programming-related tasks
- **Neural-Chat (7B)**: Great for conversational clarifications

## 🔧 Troubleshooting

### Ollama Issues
```bash
# Check if Ollama is running
ollama list

# Restart Ollama
ollama serve

# Pull model again if needed
ollama pull llama2
```

### ChromaDB Issues
```bash
# Clear vector database
rm -rf chroma_db/
# Restart app to recreate
```

### Dependencies Issues
```bash
# Clean install
pip uninstall -r requirements.txt -y
pip install -r requirements.txt
```

## 💡 Pro Tips

1. **Upload relevant documents** to improve AI suggestions
2. **Use specific task descriptions** for better clarifications
3. **Regularly export data** to Excel for backup
4. **Try different AI models** to find your preference
5. **Customize prompts** in the code for your use case

---

**Made with ❤️ for productivity enthusiasts who value privacy and open-source tools!**