import streamlit as st
from PIL import Image
import tempfile
import os

from predict import predict_image

st.markdown("""
    <style>
    .title-text{
        font-size:50px;
        font-weight: 800;
        text-align : center;
        background : -webkit-linear-gradient(45deg,#00f2fe,#4facfe);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding-bottom:10px;
        text-shadow : 2px 2px 4px rgba(0,0,0,0,1);
    }
    .subtitle-text{
       text-align : center;
       color: #666;
       font-size: 20px;
       font-weight: 300;
       margin-bottom:30px; 
    }
    </style>

    <div class="title-text">AI MRI Diagnosician</div>
    <div class="subtitle-text">Advanced Alzheimer's Detection System </div>
    <hr style="border: 1px solid #4facfe;width: 50%;margin :auto;margin-bottom:40px;">
""",unsafe_allow_html = True)

with st.form("mri_upload_form"):
   st.write("Please upload a patient's MRI"
            " scan for analysid.")
   uploaded_file = st.file_uploader("Chose an"
   "image",type = ["jpg","png","jpeg"])

   submitted = st.form_submit_button("Run AI Diagnosis")

   if submitted :
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image,caption="Uploaded MRI",width = 300)
            with tempfile.NamedTemporaryFile(delete = False,suffix = ".png") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name
            st.write("AI is analyzing the image")

            try:
                diagnosis, confidence = predict_image(tmp_path)

                st.success(f"Diagnsis : {diagnosis}")
                st.info(f"Confidence:{confidence:.2}")
            except Exception as e:
                st.error(f"Something went wrong with the prediction : {e}")

            os.remove(tmp_path)
        else:
            st.warning("Please upload an image before clicking the buttom!!!")
             
