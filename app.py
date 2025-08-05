# app.py (Flask Backend)
from flask import Flask, request, jsonify, render_template
import os
import uuid
from werkzeug.utils import secure_filename
import chatbot  # our chatbot logic
import document_analyzer  # new module for document analysis

app = Flask(__name__)

# Configuration for file uploads
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'pdf', 'png', 'jpg', 'jpeg', 'doc', 'docx'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def home():
    return render_template('ai-assistant.html')

@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    user_message = data.get('message', '')
    document_id = data.get('document_id', None)
    
    if document_id:
        # Analyze message in context of uploaded document
        response = document_analyzer.analyze_with_document(user_message, document_id)
    else:
        # Regular chatbot response
        response = chatbot.get_response(user_message)
    
    return jsonify({'response': response})

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file and allowed_file(file.filename):
        # Generate unique ID for this document
        doc_id = str(uuid.uuid4())
        filename = secure_filename(f"{doc_id}_{file.filename}")
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Process the document
        document_analyzer.process_document(filepath, doc_id)
        
        return jsonify({
            'document_id': doc_id,
            'filename': filename
        })
    
    return jsonify({'error': 'File type not allowed'}), 400

if __name__ == '__main__':
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    app.run(debug=True)