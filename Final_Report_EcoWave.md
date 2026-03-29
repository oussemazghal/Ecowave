# 🌍 AquaWatch Tunisia: Making The Invisible Visible from Space
**EcoWave 2.0 Hackathon - Final Technical Report**

---

### 👥 Team Identity
- **Team Name:** 5alsouni fi flousi
- **Project Name:** AquaWatch Tunisia
- **Members:** Oussema Zghal & Oussema Gares
- **Target Themes:** Humanitarian & Sustainable Solutions, Water Scarcity

---

## 1. Executive Summary: The Invisible Challenge
Tunisia is currently facing unprecedented levels of **water scarcity**, severely depleting underground aquifers. The core of this invisible challenge is the proliferation of **illegal agricultural boreholes (wells)**. Traditional manual inspections are physically impossible and financially draining. 

**Our Solution:** AquaWatch Tunisia is a highly scalable, data-driven SaaS platform that utilizes satellite imagery (Earth Observation), Artificial Intelligence (Computer Vision & Machine Learning), and a Conversational AI agent to **automatically detect and monitor illegal water wells** in real-time, bringing invisible underground resource theft to light.

### 🌐 Alignment with UN Sustainable Development Goals (SDGs)
Our solution is strongly aligned with:
- **SDG 6 (Clean Water & Sanitation):** Regulating unregulated pumping to preserve groundwater aquifers.
- **SDG 2 (Zero Hunger):** Securing water access for legitimate food production and preventing desertification.
- **SDG 13 (Climate Action):** Monitoring the environmental impact of non-sustainable irrigation in arid areas.
- **SDG 10 & 11 (Reduced Inequalities & Sustainable Cities):** Ensuring fair distribution of state water resources to underserved rural communities rather than illegal deep-well exploiters.

---

## 2. Technical Architecture & System Design
To build a functional, clear, and scalable solution, we engineered a hybrid architecture combining Space Tech, AI, and Big Data.

![System Architecture](file:///C:/Users/pc/Downloads/projet%20Ecowave/system/system_architecture.png)

### 🛰️ Space Tech & Data Acquisition
Our platform ingests multiple Earth Observation datasets:
- **Copernicus (ESA) Sentinel-2:** Multispectral imaging allows us to compute the **NDVI** (Normalized Difference Vegetation Index) to detect abnormal green spots (irrigation) in the middle of arid zones.
- **Thermal & Climate Indices:** Using satellite-derived Water Stress tools to identify hydrological droughts vs. artificial oases.
- **OpenStreetMap (OSM) APIs:** We cross-reference our spatial findings with official ground truth datasets (legal, registered wells) to isolate anomalies. 

### 🧠 The Hybrid Artificial Intelligence Engine
We developed a multi-layered detection pipeline to prevent false positives:
1. **Computer Vision (YOLOv5):** We train our CNN to identify distinct rectangular blue shapes in isolated zones, heavily correlating with **Solar Panels** (which power illegal water pumps off the grid).
2. **Predictive Machine Learning (Random Forest Regressor):** The system feeds the *Solar Probability*, the *NDVI Anomaly*, and the *Water Stress Index* into a proprietary `scikit-learn` Decision Tree. 
3. **Outcome:** A calculated **Global Risk Score (0% to 100%)** which automatically flags a location as 'Legal', 'Moderate Risk', or 'Critical Illegal Extraction'.

---

## 3. Product Demonstration & Interactive Dashboards

### 📊 The Analytical Dashboard
Our web platform is built securely on **Python (Flask)** and **React.js + Vite** for maximum speed.

![Dashboard Overview](file:///C:/Users/pc/Downloads/projet%20Ecowave/system/page1_demo.png)

The dashboard translates complex satellite data into clear insights. It features dynamically filtered Key Performance Indicators (KPIs), charts tracking the volume of extracted water ($m^3/day$), and real-time breakdowns of detection risks by governorate.

### 🗺️ Interactive Satellite Heatmap
![Interactive Map](file:///C:/Users/pc/Downloads/projet%20Ecowave/system/page2_demo.png)

We engineered an interactive GIS map using `Leaflet` layered with ESRI Satellite imagery.
- 🟢 **Green Clusters:** Legally declared OSM wells.
- 🔴 **Red Heatmaps:** Suspected illegal wells.

![Well Details Popup](file:///C:/Users/pc/Downloads/projet%20Ecowave/system/demo%20(details%20puits).png)
Clicking on any red zone displays a detailed popup, pulling weather data, exact coordinates, and the complete mathematical breakdown of the AI Risk Score.

---

## 4. The "AquaBot": RAG-Powered AI Assistant
To make our technology useful and fully accessible to non-technical government officials or environmental agencies, we integrated an expert AI Assistant directly into the platform.

![RAG Backend System Output](file:///C:/Users/pc/Downloads/projet%20Ecowave/system/Rag_reponse_image.png)

Powered by the **Groq API Processor (Llama-3.3-70B-Versatile)**, AquaBot utilizes **RAG (Retrieval-Augmented Generation)**. 
Unlike standard chatbots, our backend silently injects the live satellite statistics, the number of current threats, and the current mapping context straight into the prompt. The user can ask: *"What does the NDVI index mean for Sidi Bouzid today?"* and receive a highly factual, hallucination-free answer instantly.

---

## 5. Impact & Scalability
- **Clear & Useful:** Transforms raw Earth Data into an actionable "Arrest/Check List" for agricultural inspectors, saving thousands of hours.
- **Scalable Ecosystem:** Because our backend runs on asynchronous micro-threads with memory caching, it can scan the entirety of Africa, not just Tunisia.
- **Inclusivity:** Empowers rural communities by penalizing illegal mega-farms draining shared underground aquifers, securing the future of local subsistence farming.

AquaWatch Tunisia doesn't just look at space data; it translates it into deep, on-the-ground justice.
