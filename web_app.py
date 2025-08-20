from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
# ...existing code...
from app import AITutor, seed

app = Flask(__name__)
tutor = AITutor(seed)

@app.route('/')
def index():
    students = sorted(set(tutor.data['student_id']))
    concepts = sorted(set(tutor.data['concept_id']))
    return render_template('index.html', students=students, concepts=concepts)

@app.route('/next_question', methods=['POST'])
def next_question():
    student_id = int(request.form['student_id'])
    concept_id = int(request.form['concept_id'])
    suggestion = tutor.next_question(student_id, concept_id)
    return jsonify(suggestion)

@app.route('/add_interaction', methods=['POST'])
def add_interaction():
    student_id = int(request.form['student_id'])
    concept_id = int(request.form['concept_id'])
    difficulty = int(request.form['difficulty'])
    correct = int(request.form['correct'])
    tutor.add_interaction(student_id, concept_id, difficulty, correct)
    return jsonify({'status': 'ok'})

if __name__ == '__main__':
    app.run(debug=True)
