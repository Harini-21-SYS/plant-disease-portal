from flask import Flask, render_template, request, redirect, url_for, session, jsonify
import tensorflow as tf
import numpy as np
import os
from PIL import Image
from werkzeug.utils import secure_filename
import json
import anthropic

app = Flask(__name__)
app.secret_key = "secretkey"

# ── Path setup ────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ── Load model ────────────────────────────────────────────────
model = tf.keras.models.load_model("plant_model.h5")

# ── Class names (must match alphabetical order Keras used) ────
try:
    CLASS_NAMES = sorted(os.listdir("dataset/train"))
    print(f"[INFO] CLASS_NAMES : {CLASS_NAMES}")
except Exception:
    CLASS_NAMES = ["Bright_Blight", "Early_Blight", "Healthy", "Late_Blight"]
    print(f"[WARN] Fallback CLASS_NAMES : {CLASS_NAMES}")

print(f"[INFO] Model outputs: {model.output_shape[-1]}  CLASS_NAMES: {len(CLASS_NAMES)}")

# ── Anthropic client (only used for suggestion field) ─────────
_api_key = os.environ.get("ANTHROPIC_API_KEY", "")
_client  = anthropic.Anthropic(api_key=_api_key) if _api_key else None

LANG_NAMES = {
    "en": "English", "ta": "Tamil",  "hi": "Hindi",
    "te": "Telugu",  "kn": "Kannada","ml": "Malayalam",
}

# ================================================================
#  FULLY HARDCODED TRANSLATIONS
#  All 4 diseases × 6 languages — works with NO API key needed
# ================================================================
DISEASE_DATA = {

    # ── Healthy ──────────────────────────────────────────────
    "Healthy": {
        "en": {
            "name":        "Healthy",
            "description": "The plant leaf is healthy with no visible disease symptoms.",
            "treatment":   "Maintain proper watering and ensure adequate sunlight.",
            "medicine":    "No medicine needed. Continue regular plant care.",
            "suggestion":  "Monitor weekly. Ensure good air circulation and avoid overwatering.",
        },
        "ta": {
            "name":        "ஆரோக்கியமான",
            "description": "தாவர இலை ஆரோக்கியமாக உள்ளது, எந்த நோய் அறிகுறியும் இல்லை.",
            "treatment":   "சரியான நீர்ப்பாசனம் மற்றும் போதுமான சூரிய ஒளி உறுதி செய்யவும்.",
            "medicine":    "மருந்து தேவையில்லை. வழக்கமான தாவர பராமரிப்பை தொடரவும்.",
            "suggestion":  "வாரம் ஒருமுறை கண்காணிக்கவும். நல்ல காற்றோட்டம் உறுதி செய்யவும்.",
        },
        "hi": {
            "name":        "स्वस्थ",
            "description": "पौधे की पत्ती स्वस्थ है और कोई रोग के लक्षण नहीं हैं।",
            "treatment":   "उचित सिंचाई और पर्याप्त धूप सुनिश्चित करें।",
            "medicine":    "कोई दवा आवश्यक नहीं। नियमित पौधे की देखभाल जारी रखें।",
            "suggestion":  "साप्ताहिक निगरानी करें। अच्छा वायु संचार सुनिश्चित करें।",
        },
        "te": {
            "name":        "ఆరోగ్యకరమైన",
            "description": "మొక్క ఆకు ఆరోగ్యంగా ఉంది, ఎటువంటి వ్యాధి లక్షణాలు లేవు.",
            "treatment":   "సరైన నీటిపారుదల మరియు తగినంత సూర్యకాంతి నిర్ధారించండి.",
            "medicine":    "మందు అవసరం లేదు. సాధారణ మొక్క సంరక్షణ కొనసాగించండి.",
            "suggestion":  "వారానికి ఒకసారి పర్యవేక్షించండి. గాలి ప్రసరణ నిర్ధారించండి.",
        },
        "kn": {
            "name":        "ಆರೋಗ್ಯಕರ",
            "description": "ಸಸ್ಯದ ಎಲೆ ಆರೋಗ್ಯಕರವಾಗಿದೆ, ಯಾವುದೇ ರೋಗ ಲಕ್ಷಣಗಳಿಲ್ಲ.",
            "treatment":   "ಸರಿಯಾದ ನೀರಾವರಿ ಮತ್ತು ಸಾಕಷ್ಟು ಸೂರ್ಯನ ಬೆಳಕು ಖಚಿತಪಡಿಸಿ.",
            "medicine":    "ಯಾವುದೇ ಔಷಧ ಅಗತ್ಯವಿಲ್ಲ. ನಿಯಮಿತ ಸಸ್ಯ ಆರೈಕೆ ಮುಂದುವರಿಸಿ.",
            "suggestion":  "ವಾರಕ್ಕೊಮ್ಮೆ ಮೇಲ್ವಿಚಾರಣೆ ಮಾಡಿ. ಉತ್ತಮ ಗಾಳಿ ಸಂಚಾರ ಖಚಿತಪಡಿಸಿ.",
        },
        "ml": {
            "name":        "ആരോഗ്യകരം",
            "description": "ചെടിയുടെ ഇല ആരോഗ്യകരമാണ്, രോഗ ലക്ഷണങ്ങൾ ഒന്നുമില്ല.",
            "treatment":   "ശരിയായ നനവും മതിയായ സൂര്യപ്രകാശവും ഉറപ്പാക്കുക.",
            "medicine":    "മരുന്ന് ആവശ്യമില്ല. സാധാരണ ചെടി പരിചരണം തുടരുക.",
            "suggestion":  "ആഴ്ചയിലൊരിക്കൽ നിരീക്ഷിക്കുക. നല്ല വായു സഞ്ചാരം ഉറപ്പാക്കുക.",
        },
    },

    # ── Early_Blight ─────────────────────────────────────────
    "Early_Blight": {
        "en": {
            "name":        "Early Blight",
            "description": "Early Blight causes dark brown circular spots with concentric rings on older leaves.",
            "treatment":   "Remove infected leaves. Avoid wetting foliage. Rotate crops annually.",
            "medicine":    "Spray Mancozeb (2g/L) or Copper Oxychloride (3g/L) every 7–10 days.",
            "suggestion":  "Apply fungicide early morning. Remove plant debris after harvest. Use resistant varieties.",
        },
        "ta": {
            "name":        "ஆரம்ப கருகல் நோய்",
            "description": "ஆரம்ப கருகல் நோய் பழைய இலைகளில் கருப்பு-பழுப்பு வட்ட புள்ளிகளை ஏற்படுத்துகிறது.",
            "treatment":   "பாதிக்கப்பட்ட இலைகளை அகற்றவும். இலைகள் நனையாமல் பார்க்கவும். பயிர் சுழற்சி செய்யவும்.",
            "medicine":    "மான்கோசெப் (2கி/லி) அல்லது காப்பர் ஆக்சிகுளோரைடு (3கி/லி) 7-10 நாட்களுக்கு ஒருமுறை தெளிக்கவும்.",
            "suggestion":  "காலையில் பூஞ்சைக்கொல்லி தெளிக்கவும். அறுவடைக்கு பின் தாவர குப்பைகள் அகற்றவும். எதிர்ப்பு திறன் உள்ள ரகங்களை பயன்படுத்தவும்.",
        },
        "hi": {
            "name":        "अर्ली ब्लाइट",
            "description": "अर्ली ब्लाइट पुरानी पत्तियों पर गहरे भूरे गोलाकार धब्बे बनाता है जिनमें संकेंद्रित छल्ले होते हैं।",
            "treatment":   "संक्रमित पत्तियों को हटाएं। पत्तियों को गीला होने से बचाएं। फसल चक्र अपनाएं।",
            "medicine":    "मैनकोजेब (2ग्रा/लि) या कॉपर ऑक्सीक्लोराइड (3ग्रा/लि) हर 7-10 दिन में छिड़कें।",
            "suggestion":  "सुबह फफूंदनाशक छिड़कें। फसल कटाई के बाद पौधे के अवशेष हटाएं। प्रतिरोधी किस्मों का उपयोग करें।",
        },
        "te": {
            "name":        "ఎర్లీ బ్లైట్",
            "description": "ఎర్లీ బ్లైట్ పాత ఆకులపై ముదురు గోధుమ వృత్తాకార మచ్చలు కలిగిస్తుంది.",
            "treatment":   "సోకిన ఆకులను తొలగించండి. ఆకులు తడవకుండా చూడండి. పంట మార్పిడి చేయండి.",
            "medicine":    "మాంకోజెబ్ (2గ్రా/లీ) లేదా కాపర్ ఆక్సీక్లోరైడ్ (3గ్రా/లీ) 7-10 రోజులకు ఒకసారి పిచికారీ చేయండి.",
            "suggestion":  "తెల్లవారుజామున శిలీంద్రనాశకం పిచికారీ చేయండి. పంట తర్వాత మొక్క అవశేషాలు తొలగించండి.",
        },
        "kn": {
            "name":        "ಆರಂಭಿಕ ಬ್ಲೈಟ್",
            "description": "ಆರಂಭಿಕ ಬ್ಲೈಟ್ ಹಳೆಯ ಎಲೆಗಳ ಮೇಲೆ ಗಾಢ ಕಂದು ವೃತ್ತಾಕಾರದ ಚುಕ್ಕೆಗಳನ್ನು ಉಂಟುಮಾಡುತ್ತದೆ.",
            "treatment":   "ಸೋಂಕಿತ ಎಲೆಗಳನ್ನು ತೆಗೆಯಿರಿ. ಎಲೆಗಳು ತೇವವಾಗದಂತೆ ನೋಡಿಕೊಳ್ಳಿ. ಬೆಳೆ ಸರದಿ ಅನುಸರಿಸಿ.",
            "medicine":    "ಮ್ಯಾಂಕೋಜೆಬ್ (2ಗ್ರಾ/ಲೀ) ಅಥವಾ ಕಾಪರ್ ಆಕ್ಸಿಕ್ಲೋರೈಡ್ (3ಗ್ರಾ/ಲೀ) ಪ್ರತಿ 7-10 ದಿನಗಳಿಗೊಮ್ಮೆ ಸಿಂಪಡಿಸಿ.",
            "suggestion":  "ಬೆಳಿಗ್ಗೆ ಶಿಲೀಂಧ್ರನಾಶಕ ಸಿಂಪಡಿಸಿ. ಕೊಯ್ಲಿನ ನಂತರ ಸಸ್ಯ ಅವಶೇಷಗಳನ್ನು ತೆಗೆಯಿರಿ.",
        },
        "ml": {
            "name":        "എർലി ബ്ലൈറ്റ്",
            "description": "എർലി ബ്ലൈറ്റ് പഴയ ഇലകളിൽ ഇരുണ്ട തവിട്ടു വൃത്താകൃതിയിലുള്ള പാടുകൾ ഉണ്ടാക്കുന്നു.",
            "treatment":   "രോഗബാധിത ഇലകൾ നീക്കം ചെയ്യുക. ഇലകൾ നനയാതെ ശ്രദ്ധിക്കുക. വിള മാറ്റം ചെയ്യുക.",
            "medicine":    "മാങ്കോസെബ് (2ഗ്രാം/ലി) അല്ലെങ്കിൽ കോപ്പർ ഓക്സിക്ലോറൈഡ് (3ഗ്രാം/ലി) 7-10 ദിവസത്തിലൊരിക്കൽ തളിക്കുക.",
            "suggestion":  "രാവിലെ കുമിൾനാശിനി തളിക്കുക. വിളവെടുപ്പിന് ശേഷം സസ്യ അവശിഷ്ടങ്ങൾ നീക്കം ചെയ്യുക.",
        },
    },

    # ── Late_Blight ──────────────────────────────────────────
    "Late_Blight": {
        "en": {
            "name":        "Late Blight",
            "description": "Late Blight produces dark brown or black water-soaked patches on leaves and stems. Spreads rapidly in humid conditions.",
            "treatment":   "Remove and burn infected plants immediately. Improve field drainage and spacing.",
            "medicine":    "Spray Metalaxyl + Mancozeb (2.5g/L) or Cymoxanil + Mancozeb (3g/L) preventively.",
            "suggestion":  "Spray before rainy season. Avoid overhead irrigation. Store harvested produce in cool dry place.",
        },
        "ta": {
            "name":        "தாமத கருகல் நோய்",
            "description": "தாமத கருகல் நோய் இலைகளிலும் தண்டுகளிலும் கருப்பு நீர் நனைந்த திட்டுகளை உண்டாக்குகிறது. ஈர நிலையில் வேகமாக பரவுகிறது.",
            "treatment":   "பாதிக்கப்பட்ட செடிகளை உடனே அகற்றி எரிக்கவும். வயல் வடிகால் மேம்படுத்தவும்.",
            "medicine":    "மெட்டலாக்சில் + மான்கோசெப் (2.5கி/லி) அல்லது சைமோக்சானில் + மான்கோசெப் (3கி/லி) தெளிக்கவும்.",
            "suggestion":  "மழை காலத்திற்கு முன் தெளிக்கவும். மேல் நீர்ப்பாசனம் தவிர்க்கவும். அறுவடை பொருட்களை குளிர்ந்த இடத்தில் வைக்கவும்.",
        },
        "hi": {
            "name":        "लेट ब्लाइट",
            "description": "लेट ब्लाइट पत्तियों और तनों पर काले-भूरे जल-भिगोए धब्बे बनाता है। नम परिस्थितियों में तेजी से फैलता है।",
            "treatment":   "संक्रमित पौधों को तुरंत जलाएं। खेत की जल निकासी और दूरी बढ़ाएं।",
            "medicine":    "मेटालैक्सिल + मैनकोजेब (2.5ग्रा/लि) या साइमोक्सेनिल + मैनकोजेब (3ग्रा/लि) छिड़कें।",
            "suggestion":  "बरसात से पहले छिड़काव करें। ऊपर से सिंचाई न करें। फसल को ठंडी और सूखी जगह रखें।",
        },
        "te": {
            "name":        "లేట్ బ్లైట్",
            "description": "లేట్ బ్లైట్ ఆకులు మరియు కాండాలపై నల్లటి నీరు నానిన మచ్చలు కలిగిస్తుంది. తేమతో వేగంగా వ్యాపిస్తుంది.",
            "treatment":   "సోకిన మొక్కలను వెంటనే తీసి కాల్చివేయండి. పొలంలో నీటి పారుదల మెరుగుపరచండి.",
            "medicine":    "మెటలాక్సిల్ + మాంకోజెబ్ (2.5గ్రా/లీ) లేదా సైమోక్సానిల్ + మాంకోజెబ్ (3గ్రా/లీ) పిచికారీ చేయండి.",
            "suggestion":  "వర్షాకాలానికి ముందే పిచికారీ చేయండి. పైనుండి నీరు పెట్టవద్దు. పంటను చల్లని చోట నిల్వ చేయండి.",
        },
        "kn": {
            "name":        "ತಡ ಬ್ಲೈಟ್",
            "description": "ತಡ ಬ್ಲೈಟ್ ಎಲೆಗಳು ಮತ್ತು ಕಾಂಡಗಳ ಮೇಲೆ ಕಪ್ಪು ನೀರು ನೆನೆದ ಚುಕ್ಕೆಗಳನ್ನು ಉಂಟುಮಾಡುತ್ತದೆ. ತೇವ ವಾತಾವರಣದಲ್ಲಿ ವೇಗವಾಗಿ ಹರಡುತ್ತದೆ.",
            "treatment":   "ಸೋಂಕಿತ ಸಸ್ಯಗಳನ್ನು ತಕ್ಷಣ ತೆಗೆದು ಸುಡಿರಿ. ಜಮೀನಿನ ಒಳಚರಂಡಿ ಸುಧಾರಿಸಿ.",
            "medicine":    "ಮೆಟಲಾಕ್ಸಿಲ್ + ಮ್ಯಾಂಕೋಜೆಬ್ (2.5ಗ್ರಾ/ಲೀ) ಅಥವಾ ಸೈಮೋಕ್ಸಾನಿಲ್ + ಮ್ಯಾಂಕೋಜೆಬ್ (3ಗ್ರಾ/ಲೀ) ಸಿಂಪಡಿಸಿ.",
            "suggestion":  "ಮಳೆಗಾಲಕ್ಕೆ ಮೊದಲು ಸಿಂಪಡಿಸಿ. ಮೇಲಿನಿಂದ ನೀರಾವರಿ ತಪ್ಪಿಸಿ. ಕೊಯ್ಲಿನ ಉತ್ಪನ್ನಗಳನ್ನು ತಂಪಾದ ಸ್ಥಳದಲ್ಲಿ ಇಡಿ.",
        },
        "ml": {
            "name":        "ലേറ്റ് ബ്ലൈറ്റ്",
            "description": "ലേറ്റ് ബ്ലൈറ്റ് ഇലകളിലും തണ്ടുകളിലും കറുത്ത നനഞ്ഞ പാടുകൾ ഉണ്ടാക്കുന്നു. ഈർപ്പമുള്ള കാലാവസ്ഥയിൽ വേഗം പരക്കുന്നു.",
            "treatment":   "രോഗബാധിത ചെടികൾ ഉടൻ നീക്കി കത്തിക്കുക. വയലിലെ ജലനിർഗമനം മെച്ചപ്പെടുത്തുക.",
            "medicine":    "മെറ്റലാക്സിൽ + മാങ്കോസെബ് (2.5ഗ്രാം/ലി) അല്ലെങ്കിൽ സൈമോക്സാനിൽ + മാങ്കോസെബ് (3ഗ്രാം/ലി) തളിക്കുക.",
            "suggestion":  "മഴക്കാലത്തിന് മുൻപ് തളിക്കുക. മുകളിൽ നിന്ന് നനക്കരുത്. വിളവ് തണുത്ത ഇടത്ത് സൂക്ഷിക്കുക.",
        },
    },

    # ── Bright_Blight ─────────────────────────────────────────
    "Bright_Blight": {
        "en": {
            "name":        "Bright Blight",
            "description": "Bright Blight causes yellow or bright-brown patches on leaves which gradually dry out and curl.",
            "treatment":   "Ensure proper sunlight. Reduce soil moisture. Prune overcrowded branches.",
            "medicine":    "Spray Neem oil (5ml/L) or Chlorothalonil (2g/L) every 10 days.",
            "suggestion":  "Improve soil drainage. Apply potassium-rich fertilizer to strengthen leaf tissue.",
        },
        "ta": {
            "name":        "பிரைட் ப்ளைட்",
            "description": "பிரைட் ப்ளைட் இலைகளில் மஞ்சள் அல்லது பழுப்பு திட்டுகளை ஏற்படுத்துகிறது, அவை படிப்படியாக உலர்ந்து சுருண்டு விழும்.",
            "treatment":   "போதுமான சூரிய ஒளி உறுதி செய்யவும். மண் ஈரப்பதம் குறைக்கவும். அடர்ந்த கிளைகளை கத்தரிக்கவும்.",
            "medicine":    "வேப்ப எண்ணெய் (5மிலி/லி) அல்லது குளோரோதலோனில் (2கி/லி) 10 நாட்களுக்கு ஒருமுறை தெளிக்கவும்.",
            "suggestion":  "மண் வடிகால் மேம்படுத்தவும். இலை திசுக்களை வலுப்படுத்த பொட்டாசியம் உரம் இடவும்.",
        },
        "hi": {
            "name":        "ब्राइट ब्लाइट",
            "description": "ब्राइट ब्लाइट पत्तियों पर पीले या चमकीले भूरे धब्बे बनाता है जो धीरे-धीरे सूख कर मुड़ जाते हैं।",
            "treatment":   "पर्याप्त धूप सुनिश्चित करें। मिट्टी की नमी कम करें। घनी शाखाओं को काटें।",
            "medicine":    "नीम तेल (5मिली/लि) या क्लोरोथालोनिल (2ग्रा/लि) हर 10 दिन में छिड़कें।",
            "suggestion":  "मिट्टी की जल निकासी सुधारें। पत्ती ऊतक को मजबूत करने के लिए पोटेशियम उर्वरक दें।",
        },
        "te": {
            "name":        "బ్రైట్ బ్లైట్",
            "description": "బ్రైట్ బ్లైట్ ఆకులపై పసుపు లేదా గోధుమ మచ్చలు కలిగిస్తుంది, అవి క్రమంగా ఎండి చుట్టుకుంటాయి.",
            "treatment":   "తగినంత సూర్యకాంతి ఉండేలా చూడండి. మట్టి తేమ తగ్గించండి. రద్దీగా ఉన్న కొమ్మలు కత్తిరించండి.",
            "medicine":    "వేప నూనె (5మి.లీ/లీ) లేదా క్లోరోథలోనిల్ (2గ్రా/లీ) 10 రోజులకు ఒకసారి పిచికారీ చేయండి.",
            "suggestion":  "మట్టి నీటి పారుదల మెరుగుపరచండి. ఆకు కణజాలం బలపరచడానికి పొటాషియం ఎరువు వేయండి.",
        },
        "kn": {
            "name":        "ಬ್ರೈಟ್ ಬ್ಲೈಟ್",
            "description": "ಬ್ರೈಟ್ ಬ್ಲೈಟ್ ಎಲೆಗಳ ಮೇಲೆ ಹಳದಿ ಅಥವಾ ಕಂದು ಚುಕ್ಕೆಗಳನ್ನು ಉಂಟುಮಾಡುತ್ತದೆ, ಅವು ನಿಧಾನವಾಗಿ ಒಣಗಿ ಸುರುಳಿ ಸುತ್ತುತ್ತವೆ.",
            "treatment":   "ಸಾಕಷ್ಟು ಸೂರ್ಯನ ಬೆಳಕು ಖಚಿತಪಡಿಸಿ. ಮಣ್ಣಿನ ತೇವಾಂಶ ಕಡಿಮೆ ಮಾಡಿ. ದಟ್ಟವಾದ ಕೊಂಬೆಗಳನ್ನು ಕತ್ತರಿಸಿ.",
            "medicine":    "ಬೇವಿನ ಎಣ್ಣೆ (5ಮಿ.ಲೀ/ಲೀ) ಅಥವಾ ಕ್ಲೋರೋಥಾಲೋನಿಲ್ (2ಗ್ರಾ/ಲೀ) ಪ್ರತಿ 10 ದಿನಗಳಿಗೊಮ್ಮೆ ಸಿಂಪಡಿಸಿ.",
            "suggestion":  "ಮಣ್ಣಿನ ಒಳಚರಂಡಿ ಸುಧಾರಿಸಿ. ಎಲೆ ಅಂಗಾಂಶ ಬಲಪಡಿಸಲು ಪೊಟ್ಯಾಶಿಯಂ ಗೊಬ್ಬರ ಹಾಕಿ.",
        },
        "ml": {
            "name":        "ബ്രൈറ്റ് ബ്ലൈറ്റ്",
            "description": "ബ്രൈറ്റ് ബ്ലൈറ്റ് ഇലകളിൽ മഞ്ഞ അല്ലെങ്കിൽ തവിട്ടു നിറത്തിലുള്ള പാടുകൾ ഉണ്ടാക്കുന്നു, അവ ക്രമേണ ഉണങ്ങി ചുരുളുന്നു.",
            "treatment":   "മതിയായ സൂര്യപ്രകാശം ഉറപ്പാക്കുക. മണ്ണിലെ ഈർപ്പം കുറക്കുക. തിങ്ങിനിൽക്കുന്ന ശാഖകൾ കത്രിക്കുക.",
            "medicine":    "വേപ്പ് എണ്ണ (5മില്ലി/ലി) അല്ലെങ്കിൽ ക്ലോറോതലോണിൽ (2ഗ്രാം/ലി) 10 ദിവസത്തിലൊരിക്കൽ തളിക്കുക.",
            "suggestion":  "മണ്ണിലെ ജലനിർഗമനം മെച്ചപ്പെടുത്തുക. ഇലകളുടെ കോശം ബലപ്പെടുത്താൻ പൊട്ടാഷ്യം വളം ഇടുക.",
        },
    },
}

# ── User store ────────────────────────────────────────────────
USERS = {
    "test@gmail.com":  {"id": 1, "name": "Test User",  "password": "1234"},
    "admin@gmail.com": {"id": 2, "name": "Admin User", "password": "admin"},
}
_next_id = [3]

# ================================================================
#  ROUTES
# ================================================================

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email    = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user     = USERS.get(email)
        if user and user["password"] == password:
            session["user_id"]   = user["id"]
            session["user_name"] = user["name"]
            return redirect(url_for("find_disease"))
        return render_template("login.html", login_error="Invalid email or password.")
    return render_template("login.html")

@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        name     = request.form.get("name", "").strip()
        email    = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        if not name or not email or not password:
            return render_template("login.html", signup_error="All fields are required.")
        if email in USERS:
            return render_template("login.html", signup_error="Email already registered. Please log in.")
        uid = _next_id[0]; _next_id[0] += 1
        USERS[email] = {"id": uid, "name": name, "password": password}
        session["user_id"]   = uid
        session["user_name"] = name
        return redirect(url_for("find_disease"))
    return render_template("login.html")

@app.route("/find")
def find_disease():
    if "user_id" not in session:
        return redirect(url_for("login"))
    return render_template("FindDisease.html")

# ── Main prediction endpoint ──────────────────────────────────
@app.route("/predict_api", methods=["POST"])
def predict_api():
    if "user_id" not in session:
        return jsonify({"error": "login required"}), 401

    file          = request.files.get("image")
    selected_lang = request.form.get("lang", "en")

    if not file:
        return jsonify({"error": "no file"}), 400

    filename = secure_filename(file.filename) or "upload.jpg"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    # ── Preprocess ────────────────────────────────────────────
    img       = Image.open(filepath).convert("RGB")
    img       = img.resize((224, 224), Image.LANCZOS)
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # ── Predict ───────────────────────────────────────────────
    pred = model.predict(img_array, verbose=0)
    if float(pred.max()) > 1.01 or float(pred.min()) < -0.01:
        pred = tf.nn.softmax(pred).numpy()

    scores  = {CLASS_NAMES[i]: round(float(pred[0][i]) * 100, 2) for i in range(len(CLASS_NAMES))}
    index   = int(np.argmax(pred[0]))
    conf    = float(pred[0][index]) * 100
    disease = CLASS_NAMES[index]

    print(f"[PREDICT] lang={selected_lang} | scores={scores} | result={disease} ({conf:.1f}%)")

    # ── Look up translations (no API call needed) ─────────────
    lang_key = selected_lang if selected_lang in ("en","ta","hi","te","kn","ml") else "en"
    data     = DISEASE_DATA.get(disease, DISEASE_DATA["Healthy"])
    info     = data.get(lang_key) or data["en"]   # fall back to English if key missing

    return jsonify({
        "disease":     info["name"],
        "description": info["description"],
        "treatment":   info["treatment"],
        "medicine":    info["medicine"],
        "suggestion":  info["suggestion"],
        "confidence":  round(conf, 2),
        "image":       "/static/uploads/" + filename,
        "all_scores":  scores,
    })

# ── Translation API (for any extra UI text via JS) ────────────
@app.route("/translate_api", methods=["POST"])
def translate_api():
    if "user_id" not in session:
        return jsonify({"error": "login required"}), 401
    body   = request.get_json(force=True, silent=True) or {}
    lang   = body.get("lang", "en")
    fields = body.get("fields", {})
    if lang == "en" or not fields or not _client:
        return jsonify(fields)
    # Only reached if API key is set
    lang_name  = LANG_NAMES.get(lang, lang)
    data_lines = "\n".join(f'- {k}: "{v}"' for k, v in fields.items())
    key_list   = ", ".join(fields.keys())
    prompt = (
        f"Translate into {lang_name}. Return ONLY raw JSON with keys: {key_list}\n"
        f"No markdown. No explanation.\n\n{data_lines}"
    )
    try:
        msg   = _client.messages.create(model="claude-sonnet-4-6", max_tokens=1000,
                    messages=[{"role": "user", "content": prompt}])
        raw   = msg.content[0].text.strip().replace("```json","").replace("```","").strip()
        return jsonify(json.loads(raw))
    except Exception as e:
        print(f"[translate_api error] {e}")
        return jsonify(fields)

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

if __name__ == "__main__":
    app.run(debug=True)
 