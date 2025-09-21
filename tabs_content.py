    # Document Assistant Tab
    with docs_tab:
        st.header("📄 Document Assistant")
        
        # Initialize document processor
        if 'doc_processor' not in st.session_state:
            st.session_state.doc_processor = DocumentProcessor()
        
        # File upload
        uploaded_file = st.file_uploader(
            "Upload a document (PDF/TXT)",
            type=["pdf", "txt"],
            key="doc_upload"
        )
        
        if uploaded_file:
            if st.button("Process Document"):
                with st.spinner("Processing document..."):
                    if st.session_state.doc_processor.process_document(uploaded_file):
                        st.success("Document processed successfully!")
        
        # Query section
        st.subheader("Ask Questions")
        query = st.text_input("Enter your question about the document:")
        if query:
            if st.button("Search"):
                results = st.session_state.doc_processor.query_document(query)
                if results:
                    for i, result in enumerate(results, 1):
                        with st.expander(f"Result {i}"):
                            st.write("**Content:**")
                            st.write(result["content"])
                            st.write(f"**Source:** {result['source']}")
                            if "page" in result:
                                st.write(f"**Page:** {result['page']}")
    
    # Learning Plans Tab
    with plan_tab:
        st.header("📚 Learning Plans")
        
        # Plan generation section
        plan_type = st.selectbox(
            "Select Learning Path",
            ["Spring Boot", "Java", "Web Development", "Database", "Custom"]
        )
        
        if plan_type == "Custom":
            custom_topic = st.text_input("Enter your learning topic:")
        
        if st.button("Generate Learning Plan"):
            topic = custom_topic if plan_type == "Custom" else plan_type
            plan = generate_study_plan(topic)
            if plan:
                display_study_plan(plan)
        
        # Show existing plans
        st.subheader("Your Learning Plans")
        if 'study_plan' in st.session_state and st.session_state.study_plan:
            display_study_plan(st.session_state.study_plan)
