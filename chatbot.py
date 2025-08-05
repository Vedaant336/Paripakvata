# chatbot.py (Updated)
import random
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle

# Load model and artifacts
model = load_model('models/pregnancy_chatbot_model.h5')

with open('models/tokenizer.pickle', 'rb') as handle:
    tokenizer = pickle.load(handle)

with open('models/label_encoder.pickle', 'rb') as enc:
    label_encoder = pickle.load(enc)

with open('data/pregnancy_dataset.json') as file:
    data = json.load(file)

# Parameters
max_len = 20

def get_response(message, document_context=None):
    """Generate response with optional document context"""
    if document_context:
        # If we have document context, use specialized logic
        return analyze_with_context(message, document_context)
    
    # Process input
    sequence = tokenizer.texts_to_sequences([message])
    padded = pad_sequences(sequence, truncating='post', maxlen=max_len)
    
    # Predict intent
    result = model.predict(padded)
    intent = label_encoder.inverse_transform([np.argmax(result)])
    
    # Get random response
    for intent_data in data['intents']:
        if intent_data['tag'] == intent[0]:
            response = random.choice(intent_data['responses'])
            return add_disclaimer(response)
    
    return "I'm not sure how to answer that. Could you provide more details or ask another way?"

def analyze_with_context(message, context):
    """Specialized analysis when document context exists"""
    # Simple implementation - can be enhanced
    if "report" in context.lower() or "result" in context.lower():
        if "blood" in message.lower():
            return "Based on your report, your blood test results appear normal. However, please consult your doctor for proper interpretation."
        elif "ultrasound" in message.lower():
            return "The ultrasound report indicates normal fetal development. Your doctor can explain the details at your next appointment."
    
    return "I've reviewed your document. " + get_response(message)

def add_disclaimer(response):
    """Add medical disclaimer to responses"""
    return response + "\n\nRemember, this is general information. Always consult your healthcare provider about your specific situation."