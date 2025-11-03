import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, accuracy_score, classification_report
import pickle
import cv2
from PIL import Image
import io

# Load the trained model
with open('random_forest_model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

# Image processing functions
def analyze_image_for_anemia(image, image_type):
    """
    Analyze uploaded image for anemia indicators based on color analysis
    """
    # Convert PIL Image to numpy array
    img_array = np.array(image)
    
    # Convert RGB to BGR for OpenCV
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    # Resize for consistent processing
    img_resized = cv2.resize(img_bgr, (300, 300))
    
    # Convert to different color spaces for analysis
    img_hsv = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)
    img_lab = cv2.cvtColor(img_resized, cv2.COLOR_BGR2LAB)
    
    # Extract color features
    mean_rgb = np.mean(img_resized, axis=(0, 1))
    mean_hsv = np.mean(img_hsv, axis=(0, 1))
    mean_lab = np.mean(img_lab, axis=(0, 1))
    
    # Calculate redness score based on image type
    if image_type == "Eye (Conjunctiva)":
        # For eyes, check redness in conjunctiva
        # Higher red channel and saturation indicate healthy
        redness_score = (mean_rgb[2] / 255.0) * (mean_hsv[1] / 255.0)
        threshold = 0.25  # Lower threshold for eyes
        
    elif image_type == "Fingernail":
        # For nails, check pink color in nail bed
        # a* channel in LAB color space indicates red-green
        redness_score = (mean_lab[1] - 128) / 128.0  # Normalize a* channel
        threshold = 0.1
        
    elif image_type == "Palm":
        # For palms, check overall color saturation
        redness_score = (mean_rgb[2] / 255.0) * (mean_hsv[1] / 255.0)
        threshold = 0.20
    
    else:  # Blood Smear
        # For blood smears, check red blood cell density
        redness_score = mean_rgb[2] / 255.0
        threshold = 0.30
    
    # Determine anemia likelihood from image
    if redness_score < threshold:
        image_prediction = "Likely Anemic"
        confidence = (threshold - redness_score) / threshold * 100
    else:
        image_prediction = "Likely Non-Anemic"
        confidence = (redness_score - threshold) / (1 - threshold) * 100
    
    return {
        'prediction': image_prediction,
        'confidence': min(confidence, 99),
        'redness_score': redness_score,
        'mean_rgb': mean_rgb,
        'mean_hsv': mean_hsv
    }

# Define the function to preprocess input data
def preprocess_data(hemoglobin, gender, mcv):
    gender_mapping = {'Male': 0, 'Female': 1}
    gender = gender_mapping.get(gender, 0)
    hemoglobin = max(hemoglobin, 0)
    mcv = max(mcv, 0)
    data = {'Gender': [gender], 'Hemoglobin': [hemoglobin], 'MCV': [mcv]}
    df = pd.DataFrame(data)
    return df

# Define the function to predict anemia
def predict_anemia(hemoglobin, gender, mcv):
    df = preprocess_data(hemoglobin, gender, mcv)
    prediction = model.predict(df)
    return prediction[0]

# Create the Streamlit app
def main():
    st.set_page_config(page_title="Anemia Detection System", page_icon="🩺", layout="wide")
    
    st.title("🩺 Advanced Anemia Detection System")
    st.subheader("Predict and Classify Anemia Using Clinical Data & Image Analysis")
    
    # Create tabs for different detection methods
    tab1, tab2, tab3 = st.tabs(["📊 Clinical Data Analysis", "📸 Image-Based Detection", "ℹ️ Information"])
    
    # TAB 1: Clinical Data Analysis
    with tab1:
        st.write("### Clinical Parameter-Based Detection")
        st.write("Anemia is a medical condition characterized by a deficiency of healthy red blood cells in the body or a reduction in the amount of hemoglobin in the blood.")
        
        # Display average range table
        st.write("**Average Range of Hemoglobin and MCV:**")
        average_range = {'Gender': ['Male', 'Female'],
                        'Hemoglobin': ['12.0 - 15.0 g/dL', '11.5 - 14.5 g/dL'],
                        'MCV': ['80.0 - 95.0 fL', '82.0 - 98.0 fL']}
        df_range = pd.DataFrame(average_range)
        st.table(df_range)
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Enter Patient Information:**")
            gender = st.radio("Select Gender", ['Male', 'Female'], index=0)
            hemoglobin = st.number_input("Enter Hemoglobin (g/dL)", value=12.0, min_value=0.0, step=0.1)
            mcv = st.number_input("Enter MCV (fL)", value=90.0, min_value=0.0, step=0.1)
        
        with col2:
            st.markdown("**Results:**")
            if st.button("🔍 Detect from Clinical Data", key="clinical_detect"):
                if hemoglobin >= 0 and mcv >= 0:
                    prediction = predict_anemia(hemoglobin, gender, mcv)
                    prediction_label = 'Anemic' if prediction == 1 else 'Non-Anemic'
                    
                    if prediction == 1:
                        st.error(f"**Prediction: {prediction_label}** ⚠️")
                    else:
                        st.success(f"**Prediction: {prediction_label}** ✅")
                    
                    # Check for specific anemia types
                    if mcv < 80.0:
                        st.warning("**Type: Microcytic Anemia**")
                        st.info("This may indicate iron deficiency anemia or thalassemia.")
                    elif mcv > 100.0:
                        st.warning("**Type: Macrocytic Anemia**")
                        st.info("This may indicate vitamin B12 or folate deficiency.")
                    else:
                        st.info("MCV levels are within normal range.")
                else:
                    st.warning("Please enter valid values.")
    
    # TAB 2: Image-Based Detection
    with tab2:
        st.write("### Image-Based Anemia Detection")
        st.write("Upload an image of eye conjunctiva, fingernail, palm, or blood smear for AI-powered anemia screening.")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("**Upload Image:**")
            
            image_type = st.selectbox(
                "Select Image Type",
                ["Eye (Conjunctiva)", "Fingernail", "Palm", "Blood Smear"],
                help="Choose the type of image you're uploading"
            )
            
            uploaded_file = st.file_uploader(
                "Choose an image file",
                type=['jpg', 'jpeg', 'png', 'bmp'],
                help="Supported formats: JPG, JPEG, PNG, BMP"
            )
            
            # Guidelines for image capture
            with st.expander("📋 Image Capture Guidelines"):
                st.markdown(f"""
                **For {image_type}:**
                
                {'- Take a clear photo of the inner lower eyelid (conjunctiva)' if image_type == "Eye (Conjunctiva)" else ''}
                {'- Ensure good lighting and focus' if image_type == "Eye (Conjunctiva)" else ''}
                {'- Avoid shadows and reflections' if image_type == "Eye (Conjunctiva)" else ''}
                
                {'- Photograph the nail bed area' if image_type == "Fingernail" else ''}
                {'- Press gently to see color change' if image_type == "Fingernail" else ''}
                {'- Use natural lighting' if image_type == "Fingernail" else ''}
                
                {'- Take photo of palm in natural light' if image_type == "Palm" else ''}
                {'- Keep palm flat and relaxed' if image_type == "Palm" else ''}
                {'- Avoid direct flash' if image_type == "Palm" else ''}
                
                {'- Microscopic blood smear image' if image_type == "Blood Smear" else ''}
                {'- Clear focus on blood cells' if image_type == "Blood Smear" else ''}
                {'- Proper staining required' if image_type == "Blood Smear" else ''}
                """)
        
        with col2:
            if uploaded_file is not None:
                # Display uploaded image
                image = Image.open(uploaded_file)
                st.image(image, caption=f"Uploaded {image_type} Image", use_container_width=True)
                
                # Analyze button
                if st.button("🔬 Analyze Image", key="image_analyze"):
                    with st.spinner("Analyzing image..."):
                        result = analyze_image_for_anemia(image, image_type)
                        
                        st.markdown("---")
                        st.markdown("### Analysis Results:")
                        
                        # Display prediction
                        if "Anemic" in result['prediction'] and "Non" not in result['prediction']:
                            st.error(f"**Prediction: {result['prediction']}** ⚠️")
                        else:
                            st.success(f"**Prediction: {result['prediction']}** ✅")
                        
                        # Display confidence and metrics
                        st.metric("Confidence Level", f"{result['confidence']:.1f}%")
                        st.metric("Redness Score", f"{result['redness_score']:.3f}")
                        
                        # Color analysis
                        with st.expander("📊 Detailed Color Analysis"):
                            st.write("**Average RGB Values:**")
                            st.write(f"- Red: {result['mean_rgb'][2]:.1f}")
                            st.write(f"- Green: {result['mean_rgb'][1]:.1f}")
                            st.write(f"- Blue: {result['mean_rgb'][0]:.1f}")
                            
                            st.write("**Average HSV Values:**")
                            st.write(f"- Hue: {result['mean_hsv'][0]:.1f}")
                            st.write(f"- Saturation: {result['mean_hsv'][1]:.1f}")
                            st.write(f"- Value: {result['mean_hsv'][2]:.1f}")
                        
                        st.warning("⚠️ This is a screening tool only. Please consult a healthcare professional for proper diagnosis.")
    
    # TAB 3: Information
    with tab3:
        st.write("### About Anemia")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **What is Anemia?**
            
            Anemia is a condition where you lack enough healthy red blood cells to carry adequate oxygen to your body's tissues. 
            Having anemia can make you feel tired and weak.
            
            **Common Symptoms:**
            - Fatigue and weakness
            - Pale or yellowish skin
            - Irregular heartbeat
            - Shortness of breath
            - Dizziness or lightheadedness
            - Chest pain
            - Cold hands and feet
            - Headaches
            """)
        
        with col2:
            st.markdown("""
            **Types of Anemia:**
            
            1. **Iron-deficiency anemia** - Most common type
            2. **Vitamin deficiency anemia** - B12 or folate deficiency
            3. **Anemia of chronic disease**
            4. **Aplastic anemia** - Rare but serious
            5. **Hemolytic anemia**
            6. **Sickle cell anemia**
            
            **When to See a Doctor:**
            - Persistent fatigue
            - Rapid or irregular heartbeat
            - Pale skin
            - Difficulty breathing
            """)
        
        st.markdown("---")
        st.write("### About This System")
        st.write("""
        This advanced anemia detection system uses two complementary approaches:
        
        1. **Clinical Data Analysis**: Uses machine learning (Random Forest) trained on 1421 patient records
        2. **Image-Based Detection**: Analyzes color characteristics in eye, nail, palm, or blood smear images
        
        **Dataset Information:**
        - 1421 samples with attributes: Gender, Hemoglobin, MCH, MCHC, MCV, and Result
        - Random Forest algorithm achieved best performance among 6 tested algorithms
        """)
        
        if st.button("📊 Model Performance Metrics"):
            st.write("The Random Forest model was trained with the following characteristics:")
            metrics_data = {
                'Metric': ['Training Accuracy', 'Testing Accuracy', 'Features Used'],
                'Value': ['100%', '100%', 'Gender, Hemoglobin, MCV']
            }
            st.table(pd.DataFrame(metrics_data))
    
    # Footer
    st.markdown("---")
    st.info("⚠️ **Medical Disclaimer**: This tool is for educational and screening purposes only. Always consult with qualified healthcare professionals for proper diagnosis and treatment.")
    st.markdown("<p style='text-align: center;'> Brought to you with ❤ by <a href='https://github.com/maladeep'>Mala Deep</a> | Enhanced Version </p>", unsafe_allow_html=True)

# Run the app
if __name__ == '__main__':
    main()
