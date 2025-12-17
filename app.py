import streamlit as st 
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_icon='💻',
    page_title='Laptop Pricing'
)

def load_artifacts():
    
    Company_le = joblib.load('Company_le.pkl')
    TypeName_le = joblib.load('TypeName_le.pkl')
    MemoryType_le = joblib.load('MemoryType_le.pkl')
    GpuBrand_le = joblib.load('GpuBrand_le.pkl')
    OS_le = joblib.load('OS_le.pkl')
    CpuBrand_le = joblib.load('CpuBrand_le.pkl')
    
    model = joblib.load('XGB.pkl')
    
    return Company_le, TypeName_le, MemoryType_le, GpuBrand_le, OS_le, CpuBrand_le, model


def main():
    st.title("Laptops price prediction 💻")
    
    Company_le, TypeName_le, MemoryType_le, GpuBrand_le, OS_le, CpuBrand_le, model = load_artifacts()

    input_data = {}
    
    companies_list = Company_le.classes_
    company_choice = st.selectbox("Select Company:", companies_list)
    company_encoded    = Company_le.transform([company_choice])[0]

    typenames_list = TypeName_le.classes_
    typename_choice = st.selectbox("Select TypeName:", typenames_list)
    typename_encoded   = TypeName_le.transform([typename_choice])[0]
    
    inches = st.slider(
        "Select Inches:",
        min_value=10.0,
        max_value=20.0,
        value=15.6,
        step=0.1
    )
    
    ram = st.slider(
        "Select RAM (GB):",
        min_value=2,
        max_value=64,
        value=8,
        step=2
    )
    
    weight = st.slider(
        "Select Weight (kg):",
        min_value=1.0,
        max_value=5.0,
        value=2.0,
        step=0.1
    )
    
    memory_size = st.slider(
        "Select Memory Size (GB):",
        min_value=128,
        max_value=2048,
        value=512,
        step=128
    )

    memorytypes_list = MemoryType_le.classes_
    memorytype_choice = st.selectbox("Select Memory Type:", memorytypes_list)
    memorytype_encoded   = MemoryType_le.transform([memorytype_choice])[0]
    
    os_list = OS_le.classes_
    os_choice = st.selectbox("Select OS:", os_list)
    os_encoded   = OS_le.transform([os_choice])[0]    
    
    touchscreen = st.checkbox("Touchscreen")
    touchscreen = int(touchscreen)
    
    ips = st.checkbox("IPS Display")
    ips = int(ips)
    
    fullhd = st.checkbox("FullHD")
    fullhd = int(fullhd)
    
    cpu_list = CpuBrand_le.classes_
    cpu_choice = st.selectbox("Select CPU Brand:", cpu_list)
    cpu_encoded   = CpuBrand_le.transform([cpu_choice])[0]
    
    gpu_list = GpuBrand_le.classes_
    gpu_choice = st.selectbox("Select GPU Brand:", gpu_list)
    gpu_encoded   = GpuBrand_le.transform([gpu_choice])[0]

    #Making The Data Frame
    input_data = {
        "Company": [company_encoded],
        "TypeName": [typename_encoded],
        "Inches": [inches],
        "Ram": [ram],
        "Weight": [weight],
        "MemorySizeGB": [memory_size],
        "MemoryType": [memorytype_encoded],
        "OS": [os_encoded],
        "Touchscreen": [touchscreen],
        "IPS": [ips],
        "FullHD": [fullhd],
        "CpuBrand": [cpu_encoded],
        "GpuBrand": [gpu_encoded]
    }
    input_df = pd.DataFrame(input_data)
    if st.button("Predict Churn"):
        prediction = model.predict(input_df)[0]
        st.metric(label="Predicted Laptop Price", value=f"{prediction:,.2f}")
        
    st.sidebar.title("ℹ️ About this App")
    st.sidebar.markdown("""
    This app predicts the **price of a laptop** based on its specifications.

    **Features used for prediction:**
    - Company
    - Type Name
    - Screen Size (Inches)
    - RAM (GB)
    - Weight (kg)
    - Memory Size (GB) & Type (HDD/SSD/Hybrid)
    - Operating System
    - Touchscreen, IPS, FullHD indicators
    - CPU Brand
    - GPU Brand

    **Instructions:**
    - Select or input the laptop features on the main page.
    - Click 'Predict' to see the estimated price.
    """)



if __name__ == '__main__':
    main()
