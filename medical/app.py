# app.py
import streamlit as st
import pandas as pd
import json
import re
from transformers import pipeline, AutoProcessor, AutoModelForSpeechSeq2Seq, AutoTokenizer, AutoModelForCausalLM
from datetime import datetime
import sqlite3
import hashlib

# Initialize IBM Granite Models
@st.cache_resource
def load_granite_models():
    """Load IBM Granite models for different tasks"""

    # Granite Speech Model for NLP processing
    speech_pipe = pipeline("automatic-speech-recognition", model="ibm-granite/granite-speech-3.3-8b")
    speech_processor = AutoProcessor.from_pretrained("ibm-granite/granite-speech-3.3-8b")
    speech_model = AutoModelForSpeechSeq2Seq.from_pretrained("ibm-granite/granite-speech-3.3-8b")

    # Granite Code/Text Model for NLP and analysis (using available Granite model)
    try:
        granite_tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-3b-code-instruct")
        granite_model = AutoModelForCausalLM.from_pretrained("ibm-granite/granite-3b-code-instruct")
        text_generator = pipeline("text-generation",
                                model="ibm-granite/granite-3b-code-instruct",
                                tokenizer=granite_tokenizer,
                                max_length=512,
                                do_sample=True,
                                temperature=0.7)
    except:
        # Fallback to general text generation
        text_generator = pipeline("text-generation", model="gpt2")

    return {
        'speech_pipe': speech_pipe,
        'speech_processor': speech_processor,
        'speech_model': speech_model,
        'text_generator': text_generator
    }

# Initialize database
def init_database():
    """Initialize SQLite database for drug information"""
    conn = sqlite3.connect('drug_database.db')
    c = conn.cursor()

    # Create drug interactions table
    c.execute('''CREATE TABLE IF NOT EXISTS drug_interactions
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  drug1 TEXT NOT NULL,
                  drug2 TEXT NOT NULL,
                  severity TEXT NOT NULL,
                  description TEXT,
                  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')

    # Create drug information table
    c.execute('''CREATE TABLE IF NOT EXISTS drug_info
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  name TEXT NOT NULL UNIQUE,
                  generic_name TEXT,
                  category TEXT,
                  max_dose_adult REAL,
                  max_dose_child REAL,
                  contraindications TEXT,
                  side_effects TEXT,
                  alternatives TEXT)''')

    # Sample drug data
    sample_drugs = [
        ('Aspirin', 'Acetylsalicylic acid', 'NSAID', 4000.0, 80.0, 'Bleeding disorders, Peptic ulcer', 'Stomach upset, Bleeding', 'Ibuprofen, Acetaminophen'),
        ('Warfarin', 'Warfarin sodium', 'Anticoagulant', 10.0, 0.0, 'Pregnancy, Active bleeding', 'Bleeding, Bruising', 'Dabigatran, Rivaroxaban'),
        ('Ibuprofen', 'Ibuprofen', 'NSAID', 3200.0, 40.0, 'Kidney disease, Heart disease', 'Stomach upset, Dizziness', 'Aspirin, Naproxen'),
        ('Metformin', 'Metformin HCl', 'Antidiabetic', 2000.0, 0.0, 'Kidney disease, Liver disease', 'Nausea, Diarrhea', 'Glipizide, Insulin'),
        ('Lisinopril', 'Lisinopril', 'ACE Inhibitor', 40.0, 0.0, 'Pregnancy, Angioedema history', 'Dry cough, Dizziness', 'Losartan, Amlodipine')
    ]

    c.executemany('INSERT OR IGNORE INTO drug_info (name, generic_name, category, max_dose_adult, max_dose_child, contraindications, side_effects, alternatives) VALUES (?, ?, ?, ?, ?, ?, ?, ?)', sample_drugs)

    # Sample interactions
    sample_interactions = [
        ('Aspirin', 'Warfarin', 'High', 'Increased bleeding risk'),
        ('Ibuprofen', 'Warfarin', 'High', 'Increased anticoagulation effect'),
        ('Aspirin', 'Ibuprofen', 'Medium', 'Reduced cardioprotective effect of aspirin'),
        ('Metformin', 'Lisinopril', 'Low', 'Monitor kidney function'),
        ('Aspirin', 'Lisinopril', 'Low', 'May reduce antihypertensive effect')
    ]

    c.executemany('INSERT OR IGNORE INTO drug_interactions (drug1, drug2, severity, description) VALUES (?, ?, ?, ?)', sample_interactions)

    conn.commit()
    conn.close()

# Solution 1: Drug Interaction Detection System
class DrugInteractionDetector:
    def _init_(self, granite_models):
        self.granite_models = granite_models
        self.conn = sqlite3.connect('drug_database.db')

    def detect_interactions(self, drugs):
        """Detect interactions between multiple drugs using Granite AI analysis"""
        interactions = []
        c = self.conn.cursor()

        # Check database interactions
        for i, drug1 in enumerate(drugs):
            for drug2 in drugs[i+1:]:
                # Check both directions
                c.execute('SELECT * FROM drug_interactions WHERE (drug1=? AND drug2=?) OR (drug1=? AND drug2=?)',
                         (drug1, drug2, drug2, drug1))
                result = c.fetchone()
                if result:
                    interactions.append({
                        'drug1': result[1],
                        'drug2': result[2],
                        'severity': result[3],
                        'description': result[4]
                    })

        # Use Granite AI for additional analysis
        if len(drugs) > 1:
            prompt = f"Analyze drug interactions between: {', '.join(drugs)}. Identify potential risks and contraindications:"
            try:
                ai_analysis = self.granite_models['text_generator'](prompt, max_length=200, num_return_sequences=1)
                ai_insight = ai_analysis[0]['generated_text'].replace(prompt, '').strip()
            except:
                ai_insight = "AI analysis unavailable"
        else:
            ai_insight = "Need multiple drugs for interaction analysis"

        return interactions, ai_insight

# Solution 2: Age-Specific Dosage Recommendation
class DosageRecommender:
    def _init_(self, granite_models):
        self.granite_models = granite_models
        self.conn = sqlite3.connect('drug_database.db')

    def calculate_dosage(self, drug_name, age, weight=None):
        """Calculate age-appropriate dosage using Granite AI"""
        c = self.conn.cursor()
        c.execute('SELECT * FROM drug_info WHERE name=?', (drug_name,))
        drug_info = c.fetchone()

        if not drug_info:
            return {"error": f"Drug {drug_name} not found in database"}

        max_adult_dose = drug_info[4]
        max_child_dose = drug_info[5]

        # Age-based calculation
        if age < 18:
            if max_child_dose > 0:
                if weight:
                    # Weight-based pediatric dosing
                    recommended_dose = min((weight * max_child_dose / 70), max_child_dose)
                else:
                    # Age-based pediatric dosing
                    recommended_dose = max_child_dose * (age / 18)
            else:
                recommended_dose = 0  # Not recommended for children
        else:
            recommended_dose = max_adult_dose

        # Use Granite AI for dosage verification
        prompt = f"Verify dosage recommendation for {drug_name}: Age {age}, Weight {weight}kg, Calculated dose: {recommended_dose}mg. Safety check:"
        try:
            ai_verification = self.granite_models['text_generator'](prompt, max_length=150)
            safety_note = ai_verification[0]['generated_text'].replace(prompt, '').strip()
        except:
            safety_note = "AI verification unavailable"

        return {
            "drug": drug_name,
            "age": age,
            "weight": weight,
            "recommended_dose_mg": round(recommended_dose, 2),
            "max_adult_dose": max_adult_dose,
            "max_child_dose": max_child_dose,
            "safety_note": safety_note,
            "contraindications": drug_info[6]
        }

# Solution 3: Alternative Medication Suggestions
class AlternativeMedicationSuggester:
    def _init_(self, granite_models):
        self.granite_models = granite_models
        self.conn = sqlite3.connect('drug_database.db')

    def suggest_alternatives(self, drug_name, patient_conditions=None):
        """Suggest alternative medications using Granite AI"""
        c = self.conn.cursor()
        c.execute('SELECT * FROM drug_info WHERE name=?', (drug_name,))
        drug_info = c.fetchone()

        if not drug_info:
            return {"error": f"Drug {drug_name} not found"}

        # Get alternatives from database
        alternatives_text = drug_info[8]
        db_alternatives = alternatives_text.split(', ') if alternatives_text else []

        # Use Granite AI for intelligent suggestions
        conditions_text = f" with conditions: {', '.join(patient_conditions)}" if patient_conditions else ""
        prompt = f"Suggest safe alternative medications to {drug_name} for a patient{conditions_text}. Consider efficacy and safety:"

        try:
            ai_suggestions = self.granite_models['text_generator'](prompt, max_length=200)
            ai_alternatives = ai_suggestions[0]['generated_text'].replace(prompt, '').strip()
        except:
            ai_alternatives = "AI suggestions unavailable"

        return {
            "original_drug": drug_name,
            "category": drug_info[3],
            "database_alternatives": db_alternatives,
            "ai_suggestions": ai_alternatives,
            "contraindications": drug_info[6]
        }

# Solution 4: NLP-Based Drug Information Extraction
class DrugInformationExtractor:
    def _init_(self, granite_models):
        self.granite_models = granite_models

    def extract_drug_info(self, text):
        """Extract drug information from unstructured text using Granite NLP"""

        # Regular expressions for common patterns
        drug_pattern = r'\b([A-Z][a-z]+(?:in|ol|pril|mycin|cillin|zole|pine|statin|pam|zepam))\b'
        dosage_pattern = r'\b(\d+(?:\.\d+)?)\s*(mg|g|ml|tablets?|capsules?|units?)\b'
        frequency_pattern = r'\b(once|twice|three times|four times|daily|bid|tid|qid|q\d+h)\b'

        # Extract using regex
        drugs = re.findall(drug_pattern, text, re.IGNORECASE)
        dosages = re.findall(dosage_pattern, text, re.IGNORECASE)
        frequencies = re.findall(frequency_pattern, text, re.IGNORECASE)

        # Use Granite AI for advanced extraction
        prompt = f"Extract structured drug information (drug names, dosages, frequencies, instructions) from: '{text}'"

        try:
            ai_extraction = self.granite_models['text_generator'](prompt, max_length=300)
            ai_structured = ai_extraction[0]['generated_text'].replace(prompt, '').strip()
        except:
            ai_structured = "AI extraction unavailable"

        return {
            "original_text": text,
            "extracted_drugs": list(set(drugs)),
            "extracted_dosages": dosages,
            "extracted_frequencies": frequencies,
            "ai_structured_extraction": ai_structured
        }

    def process_audio_prescription(self, audio_file):
        """Process audio prescription using Granite Speech model"""
        try:
            # Use Granite speech recognition
            result = self.granite_models['speech_pipe'](audio_file)
            transcribed_text = result["text"]

            # Extract drug information from transcribed text
            extracted_info = self.extract_drug_info(transcribed_text)
            extracted_info["transcribed_audio"] = transcribed_text

            return extracted_info
        except Exception as e:
            return {"error": f"Audio processing failed: {str(e)}"}

# Solution 5: Streamlit User Interface
def main():
    st.set_page_config(
        page_title="Drug Interaction Detection System - IBM Granite",
        page_icon="💊",
        layout="wide"
    )

    st.title("🏥 Drug Interaction Detection System")
    st.subtitle("Powered by IBM Granite AI Models")

    # Initialize database and models
    init_database()
    granite_models = load_granite_models()

    # Initialize system components
    interaction_detector = DrugInteractionDetector(granite_models)
    dosage_recommender = DosageRecommender(granite_models)
    alternative_suggester = AlternativeMedicationSuggester(granite_models)
    info_extractor = DrugInformationExtractor(granite_models)

    # Sidebar for navigation
    st.sidebar.title("Navigation")
    selected_feature = st.sidebar.selectbox(
        "Choose Feature:",
        ["Drug Interaction Detection", "Dosage Recommendations", "Alternative Medications", "Drug Info Extraction", "Audio Processing"]
    )

    if selected_feature == "Drug Interaction Detection":
        st.header("🚨 Drug Interaction Detection")

        drugs_input = st.text_area("Enter drugs (one per line):", value="Aspirin\nWarfarin\nIbuprofen")
        drugs = [drug.strip() for drug in drugs_input.split('\n') if drug.strip()]

        if st.button("Check Interactions"):
            if len(drugs) >= 2:
                interactions, ai_insight = interaction_detector.detect_interactions(drugs)

                st.subheader("Detected Interactions:")
                for interaction in interactions:
                    severity_color = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}
                    st.write(f"{severity_color.get(interaction['severity'], '⚪')} *{interaction['drug1']} + {interaction['drug2']}*")
                    st.write(f"Severity: {interaction['severity']}")
                    st.write(f"Description: {interaction['description']}")
                    st.write("---")

                if not interactions:
                    st.success("No known interactions found in database")

                st.subheader("AI Analysis:")
                st.info(ai_insight)
            else:
                st.warning("Please enter at least 2 drugs")

    elif selected_feature == "Dosage Recommendations":
        st.header("💉 Age-Specific Dosage Recommendations")

        col1, col2, col3 = st.columns(3)
        with col1:
            drug_name = st.selectbox("Select Drug:", ["Aspirin", "Warfarin", "Ibuprofen", "Metformin", "Lisinopril"])
        with col2:
            age = st.number_input("Patient Age:", min_value=0, max_value=120, value=35)
        with col3:
            weight = st.number_input("Patient Weight (kg):", min_value=0.0, max_value=200.0, value=70.0)

        if st.button("Calculate Dosage"):
            dosage_info = dosage_recommender.calculate_dosage(drug_name, age, weight)

            if "error" not in dosage_info:
                st.subheader("Dosage Recommendation:")
                st.metric("Recommended Dose", f"{dosage_info['recommended_dose_mg']} mg")

                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"*Max Adult Dose:* {dosage_info['max_adult_dose']} mg")
                    st.write(f"*Max Child Dose:* {dosage_info['max_child_dose']} mg")
                with col2:
                    st.write(f"*Patient Age:* {dosage_info['age']} years")
                    st.write(f"*Patient Weight:* {dosage_info['weight']} kg")

                st.subheader("Safety Information:")
                st.warning(f"*Contraindications:* {dosage_info['contraindications']}")
                st.info(f"*AI Safety Check:* {dosage_info['safety_note']}")
            else:
                st.error(dosage_info["error"])

    elif selected_feature == "Alternative Medications":
        st.header("🔄 Alternative Medication Suggestions")

        drug_name = st.selectbox("Select Drug:", ["Aspirin", "Warfarin", "Ibuprofen", "Metformin", "Lisinopril"])

        conditions = st.multiselect(
            "Patient Conditions (optional):",
            ["Diabetes", "Hypertension", "Heart Disease", "Kidney Disease", "Liver Disease", "Pregnancy"]
        )

        if st.button("Get Alternatives"):
            alternatives = alternative_suggester.suggest_alternatives(drug_name, conditions)

            if "error" not in alternatives:
                st.subheader(f"Alternatives to {alternatives['original_drug']}:")
                st.write(f"*Drug Category:* {alternatives['category']}")

                st.write("*Database Alternatives:*")
                for alt in alternatives['database_alternatives']:
                    st.write(f"• {alt}")

                st.subheader("AI Suggestions:")
                st.info(alternatives['ai_suggestions'])

                if alternatives['contraindications']:
                    st.warning(f"*Contraindications:* {alternatives['contraindications']}")
            else:
                st.error(alternatives["error"])

    elif selected_feature == "Drug Info Extraction":
        st.header("📝 NLP-Based Drug Information Extraction")

        extraction_method = st.radio("Choose Input Method:", ["Text Input", "Upload Text File"])

        if extraction_method == "Text Input":
            text_input = st.text_area(
                "Enter prescription text:",
                value="Patient should take Aspirin 325mg twice daily and Metformin 500mg once daily with meals."
            )

            if st.button("Extract Information"):
                extracted = info_extractor.extract_drug_info(text_input)

                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("Extracted Elements:")
                    st.write(f"*Drugs:* {', '.join(extracted['extracted_drugs'])}")
                    st.write(f"*Dosages:* {extracted['extracted_dosages']}")
                    st.write(f"*Frequencies:* {extracted['extracted_frequencies']}")

                with col2:
                    st.subheader("AI Structured Extraction:")
                    st.info(extracted['ai_structured_extraction'])

        else:
            uploaded_file = st.file_uploader("Choose a text file", type=['txt'])
            if uploaded_file is not None:
                text_content = uploaded_file.read().decode('utf-8')
                st.text_area("File Content:", value=text_content, height=200)

                if st.button("Extract from File"):
                    extracted = info_extractor.extract_drug_info(text_content)

                    st.subheader("Extraction Results:")
                    st.json(extracted)

    elif selected_feature == "Audio Processing":
        st.header("🎤 Audio Prescription Processing")
        st.write("Upload an audio file containing prescription information")

        audio_file = st.file_uploader("Choose an audio file", type=['wav', 'mp3', 'flac', 'm4a'])

        if audio_file is not None:
            st.audio(audio_file)

            if st.button("Process Audio"):
                with st.spinner("Processing audio with Granite Speech model..."):
                    try:
                        # Save uploaded file temporarily
                        with open("temp_audio.wav", "wb") as f:
                            f.write(audio_file.read())

                        # Process with Granite models
                        result = info_extractor.process_audio_prescription("temp_audio.wav")

                        if "error" not in result:
                            st.subheader("Transcription:")
                            print("Audio processing complete.") # Added placeholder

if __name__ == '__main__':
    main()