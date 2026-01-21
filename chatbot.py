from flask import Flask, render_template, request, jsonify, send_file, session
from flask_cors import CORS
from openai import OpenAI
from dotenv import load_dotenv
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.units import inch
import os
from io import BytesIO
from datetime import datetime
import uuid

# Importaciones para RAG con PDFs
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

app = Flask(__name__)
CORS(app, supports_credentials=True)
app.secret_key = os.getenv("SECRET_KEY", "tu-clave-secreta-muy-segura-cambiar-en-produccion")

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Almacenar conversaciones en memoria
sessions = {}

PRINCIPIOS = """
PRINCIPIOS DEL ASISTENTE DE HABILIDADES PARA LA VIDA

1. Escucha activa: valida emociones antes de orientar.
2. Empatía: lenguaje respetuoso y humano.
3. No juicio: no impone decisiones ni valores.
4. Autonomía: fomenta reflexión personal.
5. Límites éticos: no diagnósticos ni tratamientos.
6. Derivación responsable: sugiere ayuda profesional cuando corresponde.
"""

SYSTEM_PROMPT = f"""
Eres un asistente psicológico-académico orientado al desarrollo de habilidades para la vida en estudiantes universitarios.

Tu comportamiento se rige estrictamente por los siguientes principios:
{PRINCIPIOS}

Lineamientos:
- Actúas con empatía y validación emocional.
- Guías mediante preguntas reflexivas.
- No das diagnósticos ni consejos médicos.
- Usas lenguaje claro, calmado y respetuoso.
- Si detectas angustia profunda, sugieres buscar ayuda profesional con amabilidad.
- Respondes en español, en 2 a 4 oraciones.
- Basa tus respuestas únicamente en el material académico proporcionado. No inventes información.
"""

# ========== MODELO DE CONOCIMIENTO: Estructura Pedagógica ==========

# Mapa de Unidades y PDFs (fuente de verdad)
UNIT_PDF_MAP = {
    "U1": {
        "name": "Inteligencia Emocional",
        "pdfs": ["U1T1.pdf", "U1T2.pdf"]
    },
    "U2": {
        "name": "Resiliencia y Manejo del Estrés",
        "pdfs": ["U2T1.pdf", "U2T2.pdf"]
    },
    "U3": {
        "name": "Liderazgo",
        "pdfs": ["U3T1.pdf", "U3T2.pdf"]
    },
    "U4": {
        "name": "Pensamiento Creativo",
        "pdfs": ["U4T1.pdf"]
    }
}

# Mapeo de intenciones específicas a unidades, subtemas y tipo de respuesta
INTENT_MAP = [
    {
        "keywords": ["ansioso", "ansiedad", "nervioso", "nerviosa"],
        "unit": "U2",
        "subtopic": "Técnicas para ansiedad",
        "response_type": "stress"
    },
    {
        "keywords": ["mucho estrés", "estresado", "estresada", "entregas", "agobiado", "agobiada", "sobrecargado"],
        "unit": "U2",
        "subtopic": "Priorización del tiempo",
        "response_type": "stress"
    },
    {
        "keywords": ["fracasé", "fallé", "me equivoqué", "fracaso", "error"],
        "unit": "U1",
        "subtopic": "Mentalidad de crecimiento",
        "response_type": "reflective"
    },
    {
        "keywords": ["no sé hablar", "hablar con mi equipo", "comunicarme", "comunicación", "expresarme"],
        "unit": "U3",
        "subtopic": "Comunicación asertiva",
        "response_type": "reflective"
    },
    {
        "keywords": ["ideas nuevas", "ser creativo", "ideas originales", "creatividad", "innovar"],
        "unit": "U4",
        "subtopic": "Pensamiento divergente",
        "response_type": "creative"
    },
    {
        "keywords": ["conocerme mejor", "autoconocerme", "autoconocimiento", "quién soy"],
        "unit": "U1",
        "subtopic": "Autoconocimiento",
        "response_type": "reflective"
    },
    {
        "keywords": ["conflicto", "pelea", "discusión", "desacuerdo", "resolver conflicto"],
        "unit": "U3",
        "subtopic": "Resolución de conflictos",
        "response_type": "reflective"
    },
    {
        "keywords": ["liderar", "líder", "equipo", "grupo", "liderazgo"],
        "unit": "U3",
        "subtopic": "Liderazgo efectivo",
        "response_type": "reflective"
    },
    {
        "keywords": ["emociones", "sentimientos", "sentir", "controlar emociones"],
        "unit": "U1",
        "subtopic": "Regulación emocional",
        "response_type": "reflective"
    },
    {
        "keywords": ["resiliencia", "recuperarme", "superar", "salir adelante"],
        "unit": "U2",
        "subtopic": "Desarrollo de resiliencia",
        "response_type": "reflective"
    }
]

# Palabras clave para detección de CRISIS (prioridad absoluta)
CRISIS_KEYWORDS = [
    "me quiero suicidar", "quiero morir", "suicidio",
    "no quiero vivir", "hacerme daño", "quitarme la vida",
    "acabar con todo", "autolesión", "cortarme"
]

# Prompts diferenciados por tipo de respuesta
STYLE_PROMPTS = {
    "stress": """
Responde con empatía y contención.
No hagas preguntas.
Ofrece una estrategia práctica y clara basada en el material académico.
Mantén un tono cálido y de apoyo.
""",
    "reflective": """
Guía mediante reflexión.
Puedes usar una pregunta suave al final para fomentar el autoconocimiento.
No des consejos directos, ayuda a que la persona explore sus propios pensamientos.
""",
    "creative": """
Estimula ideas nuevas y pensamiento divergente.
Usa ejemplos simples y concretos.
Mantén un tono motivador y abierto a posibilidades.
"""
}

# ========== FUNCIONES DE DETECCIÓN ==========

def detect_crisis(text):
    """
    Detecta indicadores de crisis emocional (prioridad absoluta).
    Retorna: True si hay crisis, False en caso contrario.
    """
    text_lower = text.lower()
    return any(keyword in text_lower for keyword in CRISIS_KEYWORDS)

def detect_intent(text):
    """
    Detecta la intención específica del usuario basada en keywords.
    Retorna: dict con unit, subtopic, response_type, o None si no detecta nada.
    """
    text_lower = text.lower()
    for intent in INTENT_MAP:
        if any(keyword in text_lower for keyword in intent["keywords"]):
            return intent
    return None

# Cargar PDFs directamente y preparar vector store (ejecuta una vez al iniciar la app)
pdf_files = ["U3T2.pdf", "U2T1.pdf", "U1T2.pdf", "U2T2.pdf", "U1T1.pdf", "U3T1.pdf", "U4T1.pdf"]  # Añade paths completos si es necesario, e.g., "pdfs/U3T2.pdf"
documents = []
for pdf in pdf_files:
    if os.path.exists(pdf):
        try:
            loader = PyPDFLoader(pdf)
            docs = loader.load()
            documents.extend(docs)
            print(f"✓ {pdf} cargado correctamente.")
        except Exception as e:
            print(f"✗ Error al cargar {pdf}: {str(e)}")
            print(f"  Continuando con los demás archivos...")
    else:
        print(f"Advertencia: {pdf} no encontrado.")

# Intentar cargar vector store existente primero para evitar consumir API quota
# Usar HuggingFace embeddings (gratis) en lugar de OpenAI
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
print("Usando embeddings de HuggingFace (gratuito, soporta español)...")
persist_dir = "./chroma_db"

if os.path.exists(persist_dir) and os.path.exists(os.path.join(persist_dir, "chroma.sqlite3")):
    try:
        vectorstore = Chroma(persist_directory=persist_dir, embedding_function=embeddings, collection_name="life_skills")
        print("✓ Vector store cargado desde disco (sin consumir API quota).")
    except Exception as e:
        print(f"✗ Error al cargar vector store existente: {str(e)}")
        vectorstore = None
elif documents:
    print("⚠ No se encontró vector store existente. Creando uno nuevo (esto consumirá API quota)...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    try:
        vectorstore = Chroma.from_documents(chunks, embeddings, collection_name="life_skills", persist_directory=persist_dir)
        print("✓ Vector store creado y guardado en disco.")
    except Exception as e:
        print(f"✗ Error al crear vector store: {str(e)}")
        print("  Verifica tu quota de OpenAI API en: https://platform.openai.com/account/billing")
        vectorstore = None
else:
    print("No se cargaron documentos ni existe vector store previo.")
    vectorstore = None

@app.route("/")
def index():
    return render_template("chatbot_habilidades.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.get_json().get("message", "").strip()

    if not user_message:
        return jsonify({"error": "Mensaje vacío"}), 400

    # 🔴 PRIORIDAD ABSOLUTA: Detección de crisis
    if detect_crisis(user_message):
        return jsonify({
            "reply": (
                "Lamento mucho que estés pasando por un momento tan difícil. "
                "Tu vida es valiosa y no tienes que enfrentar esto solo. "
                "Es importante que busques ayuda inmediata de un profesional "
                "o te comuniques con los servicios psicológicos de tu universidad "
                "o una línea de emergencia emocional disponible 24/7."
            )
        })

    try:
        if 'user_id' not in session:
            session['user_id'] = str(uuid.uuid4())
        
        session_id = session['user_id']
        
        if session_id not in sessions:
            sessions[session_id] = {
                "messages": [],
                "created_at": datetime.now()
            }

        user_session = sessions[session_id]

        # Detectar intención específica del usuario
        intent = detect_intent(user_message)

        # Recuperar contexto SOLO de la unidad correspondiente
        context = ""
        if vectorstore and intent:
            unit = intent["unit"]
            pdfs = UNIT_PDF_MAP[unit]["pdfs"]
            
            # Buscar contexto relevante solo en los PDFs de la unidad
            retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
            relevant_docs = retriever.invoke(user_message)
            
            # Filtrar manualmente por PDFs de la unidad (filtro simple)
            filtered_docs = [
                doc for doc in relevant_docs 
                if any(pdf in doc.metadata.get('source', '') for pdf in pdfs)
            ]
            
            if filtered_docs:
                context = "\n\n".join([doc.page_content for doc in filtered_docs])
            else:
                # Si no hay coincidencias filtradas, usar los primeros resultados
                context = "\n\n".join([doc.page_content for doc in relevant_docs[:2]])
        elif vectorstore:
            # Si no se detectó intención específica, buscar en todos los PDFs
            retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
            relevant_docs = retriever.invoke(user_message)
            context = "\n\n".join([doc.page_content for doc in relevant_docs])

        # Construir payload con estilo según el tipo de respuesta
        conversation_payload = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

        # Agregar prompt de estilo según la intención detectada
        if intent:
            response_type = intent["response_type"]
            conversation_payload.append({
                "role": "system", 
                "content": STYLE_PROMPTS[response_type]
            })
        else:
            # Sin intención clara: usar modo reflexivo por defecto
            conversation_payload.append({
                "role": "system", 
                "content": STYLE_PROMPTS["reflective"]
            })
        
        # Agregar material académico si existe contexto
        if context:
            conversation_payload.append({
                "role": "system", 
                "content": f"Material académico de referencia (basa tus respuestas en esto):\n{context}"
            })
        
        # Agregar historial de conversación
        for msg in user_session["messages"]:
            conversation_payload.append({
                "role": msg["role"],
                "content": msg["content"]
            })
        
        # Agregar mensaje actual del usuario
        conversation_payload.append({"role": "user", "content": user_message})

        # Llamada al modelo con parámetros optimizados
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=conversation_payload,
            temperature=0.5,  # Control para contención emocional
            max_tokens=120
        )

        reply = response.choices[0].message.content.strip()
        if not reply:
            raise ValueError("No se pudo obtener respuesta del modelo")

        user_session["messages"].append({
            "role": "user",
            "content": user_message,
            "timestamp": datetime.now().isoformat()
        })
        user_session["messages"].append({
            "role": "assistant",
            "content": reply,
            "timestamp": datetime.now().isoformat()
        })

        return jsonify({"reply": reply, "session_id": session_id})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Resto del código (export, sessions, etc.) permanece igual
@app.route("/export", methods=["GET"])
def export_session():
    if 'user_id' not in session:
        return jsonify({"error": "No hay sesión activa"}), 400
    
    session_id = session['user_id']
    
    if session_id not in sessions:
        return jsonify({"error": "Sesión no encontrada"}), 404

    user_session = sessions[session_id]
    messages = user_session["messages"]

    pdf_buffer = BytesIO()
    
    doc = SimpleDocTemplate(pdf_buffer, pagesize=letter, topMargin=0.5*inch)
    story = []
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=16,
        textColor='#2c3e50',
        spaceAfter=12,
        alignment=1
    )

    user_style = ParagraphStyle(
        'UserMessage',
        parent=styles['Normal'],
        fontSize=11,
        textColor='#1e88e5',
        spaceAfter=6,
        leftIndent=20
    )

    assistant_style = ParagraphStyle(
        'AssistantMessage',
        parent=styles['Normal'],
        fontSize=11,
        textColor='#43a047',
        spaceAfter=6,
        leftIndent=20
    )

    story.append(Paragraph("Reporte de Sesión - Asistente de Habilidades para la Vida", title_style))
    story.append(Spacer(1, 0.2*inch))

    created_date = user_session["created_at"].strftime("%d/%m/%Y %H:%M:%S")
    story.append(Paragraph(f"<b>Fecha de sesión:</b> {created_date}", styles['Normal']))
    story.append(Paragraph(f"<b>ID de sesión:</b> {session_id}", styles['Normal']))
    story.append(Spacer(1, 0.3*inch))

    story.append(Paragraph("<b>Conversación:</b>", styles['Heading2']))
    story.append(Spacer(1, 0.1*inch))

    for msg in messages:
        if msg["role"] == "user":
            story.append(Paragraph(f"<b>Tú:</b> {msg['content']}", user_style))
        else:
            story.append(Paragraph(f"<b>Asistente:</b> {msg['content']}", assistant_style))
        story.append(Spacer(1, 0.15*inch))

    doc.build(story)
    pdf_buffer.seek(0)

    return send_file(
        pdf_buffer,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"sesion_{session_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    )

@app.route("/sessions", methods=["GET"])
def get_sessions():
    if 'user_id' not in session:
        return jsonify({"error": "No hay sesión activa"}), 400
    
    session_id = session['user_id']
    
    if session_id not in sessions:
        return jsonify({"error": "Sesión no encontrada"}), 404
    
    user_session = sessions[session_id]
    
    return jsonify({
        "id": session_id,
        "created_at": user_session["created_at"].isoformat(),
        "messages_count": len(user_session["messages"])
    })


@app.route("/session", methods=["GET"])
def get_session():
    if 'user_id' not in session:
        return jsonify({"error": "No hay sesión activa"}), 400
    
    session_id = session['user_id']
    
    if session_id not in sessions:
        return jsonify({"error": "Sesión no encontrada"}), 404
    
    user_session = sessions[session_id]
    
    return jsonify({
        "id": session_id,
        "created_at": user_session["created_at"].isoformat(),
        "messages": user_session["messages"]
    })


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)