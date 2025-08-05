# document_analyzer.py
import os
import PyPDF2
import pytesseract
from PIL import Image
import spacy
import pickle

# Load NLP model
nlp = spacy.load("en_core_web_sm")

# Document storage
DOCUMENT_DB = {}

def process_document(filepath, doc_id):
    """Extract and process text from various document types"""
    text = ""
    
    if filepath.lower().endswith('.pdf'):
        # PDF processing
        with open(filepath, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text += page.extract_text()
    
    elif filepath.lower().endswith(('.png', '.jpg', '.jpeg')):
        # Image processing
        text = pytesseract.image_to_string(Image.open(filepath))
    
    # Process text with NLP
    doc = nlp(text)
    
    # Store processed document
    DOCUMENT_DB[doc_id] = {
        'filepath': filepath,
        'raw_text': text,
        'processed': doc,
        'entities': [(ent.text, ent.label_) for ent in doc.ents]
    }
    
    # Save document database
    with open('document_db.pickle', 'wb') as f:
        pickle.dump(DOCUMENT_DB, f)

def analyze_with_document(question, doc_id):
    """Analyze question in context of document"""
    if doc_id not in DOCUMENT_DB:
        return "Sorry, I couldn't find that document. Please upload it again."
    
    doc_data = DOCUMENT_DB[doc_id]
    question_doc = nlp(question)
    
    # Find relevant sections (simple implementation)
    relevant_sections = []
    for sent in doc_data['processed'].sents:
        if any(token.text.lower() in question.lower() for token in sent):
            relevant_sections.append(str(sent))
    
    if not relevant_sections:
        return "I couldn't find specific information about this in your document. Would you like to ask a general question instead?"
    
    # Simple response generation
    response = f"Based on your document, here's what I found:\n\n"
    response += "\n".join(f"- {section}" for section in relevant_sections[:3])  # Show top 3 relevant sections
    response += "\n\nRemember to consult your doctor about any medical concerns."
    
    return response

def load_document_db():
    """Load saved document database"""
    global DOCUMENT_DB
    try:
        with open('document_db.pickle', 'rb') as f:
            DOCUMENT_DB = pickle.load(f)
    except (FileNotFoundError, EOFError):
        DOCUMENT_DB = {}

# Load existing documents on startup
load_document_db()