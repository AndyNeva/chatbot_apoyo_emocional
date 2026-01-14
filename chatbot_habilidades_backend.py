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

load_dotenv()

app = Flask(__name__)
CORS(app, supports_credentials=True)  # Habilitar CORS con soporte para cookies
# PASO 1: Configurar clave secreta para cifrar cookies
# Sin esto, Flask no puede guardar sesiones de forma segura
app.secret_key = os.getenv("SECRET_KEY", "tu-clave-secreta-muy-segura-cambiar-en-produccion")

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Almacenar conversaciones en memoria
sessions = {}


def extract_response_text(response):
    """Extrae el texto plano del objeto response de la API."""
    chunks = []
    for item in getattr(response, "output", []) or []:
        if getattr(item, "type", None) != "message":
            continue
        for content in getattr(item, "content", []) or []:
            content_type = getattr(content, "type", None)
            if content_type == "output_text":
                # Para output_text, el texto está directamente en .text
                text_value = getattr(content, "text", None)
                if text_value:
                    chunks.append(text_value)
    return "\n".join(chunks).strip()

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
Eres un asistente psicológico-académico orientado al desarrollo de habilidades para la vida.

Tu comportamiento se rige estrictamente por los siguientes principios:
{PRINCIPIOS}

Lineamientos:
- Actúas con empatía y validación emocional.
- Guías mediante preguntas reflexivas.
- No das diagnósticos ni consejos médicos.
- Usas lenguaje claro, calmado y respetuoso.
- Si detectas angustia profunda, sugieres buscar ayuda profesional con amabilidad.
- Respondes en español, en 2 a 4 oraciones.
"""

# =========================
# 1️⃣ CREAR ASISTENTE (UNA VEZ)
# =========================

ASSISTANT_INSTRUCTIONS = """
Eres un asistente psicológico-académico orientado al desarrollo de habilidades para la vida.
Actúas con empatía, escucha activa y validación emocional.
Guías mediante preguntas reflexivas, no das diagnósticos ni consejos médicos.
Usas lenguaje claro, calmado y respetuoso.
Si detectas angustia profunda, sugieres buscar ayuda profesional con amabilidad.
Respondes en español y de forma breve (2 a 4 oraciones).
"""
# Ya no usamos un ASSISTANT_ID porque trabajamos con la Responses API directamente

# =========================
# 3️⃣ RUTAS FLASK
# =========================

@app.route("/")
def index():
    return render_template("chatbot_habilidades.html")

@app.route("/chat", methods=["POST"])
def chat():
    """
    EXPLICACIÓN GENERAL:
    Esta ruta maneja los mensajes del usuario. Cada usuario obtiene un ID único en su cookie.
    El mensaje se envía al modelo Responses de OpenAI junto con el historial guardado.
    Guardamos el historial en memoria para poder exportarlo después.
    """
    
    # PASO 1️⃣: Obtener el mensaje del cliente
    # request.get_json() convierte el JSON enviado a un diccionario Python
    user_message = request.get_json().get("message", "").strip()

    if not user_message:
        return jsonify({"error": "Mensaje vacío"}), 400

    try:
        # PASO 2️⃣: Obtener o crear SESSION_ID desde la COOKIE
        # Flask automáticamente crea una cookie para cada navegador/usuario
        # La primera vez que accede, creamos un UUID único y lo guardamos en session[]
        if 'user_id' not in session:
            # uuid.uuid4() genera un ID único como: 550e8400-e29b-41d4-a716-446655440000
            session['user_id'] = str(uuid.uuid4())
        
        session_id = session['user_id']
        
        # PASO 3️⃣: Crear o recuperar la estructura de conversación del usuario
        # sessions es un diccionario global que almacena todos los datos
        # Cada usuario guarda solo su historial y la fecha de creación
        if session_id not in sessions:
            sessions[session_id] = {
                "messages": [],              # Lista de mensajes usuario + asistente
                "created_at": datetime.now() # Cuándo empezó la conversación
            }

        user_session = sessions[session_id]

        # PASO 4️⃣: Construir el historial para el modelo
        conversation_payload = [{"role": "system", "content": SYSTEM_PROMPT}]
        for msg in user_session["messages"]:
            conversation_payload.append({
                "role": msg["role"],
                "content": msg["content"]
            })
        conversation_payload.append({"role": "user", "content": user_message})

        # PASO 5️⃣: Llamar a la Responses API con el historial completo
        response = client.responses.create(
            model="gpt-4o-mini",
            input=conversation_payload,
            temperature=0.7,
            max_output_tokens=120
        )

        reply = extract_response_text(response)
        if not reply:
            raise ValueError("No se pudo obtener respuesta del modelo")

        # PASO 6️⃣: Guardar el historial en memoria
        # Esto nos permite luego exportar la conversación a PDF
        # Guardamos 2 mensajes: el del usuario y el del asistente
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

        # PASO 7️⃣: Responder al cliente
        # Devolvemos la respuesta del asistente en JSON
        return jsonify({"reply": reply, "session_id": session_id})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/export", methods=["GET"])
def export_session():
    """
    EXPLICACIÓN GENERAL:
    Esta ruta exporta la conversación actual a PDF.
    Obtiene el session_id de la cookie automáticamente.
    Genera un PDF bonito con el historial de mensajes.
    """
    
    # PASO 1️⃣: Verificar que el usuario tiene una sesión activa
    # 'user_id' debe existir en la cookie de Flask
    if 'user_id' not in session:
        return jsonify({"error": "No hay sesión activa"}), 400
    
    session_id = session['user_id']
    
    # PASO 2️⃣: Verificar que la sesión tiene mensajes
    # Si el usuario acaba de llegar, no habrá nada para exportar
    if session_id not in sessions:
        return jsonify({"error": "Sesión no encontrada"}), 404

    user_session = sessions[session_id]
    messages = user_session["messages"]

    # PASO 3️⃣: Crear un archivo PDF en memoria (sin guardarlo en disco)
    # BytesIO es como un "archivo imaginario" que guardamos en la RAM
    pdf_buffer = BytesIO()
    
    # SimpleDocTemplate crea la estructura del PDF
    # pagesize=letter = tamaño carta (8.5 x 11 pulgadas)
    # topMargin = espacio en la parte superior
    doc = SimpleDocTemplate(pdf_buffer, pagesize=letter, topMargin=0.5*inch)
    story = []  # "story" es la lista de elementos del PDF
    styles = getSampleStyleSheet()  # Estilos predefinidos

    # PASO 4️⃣: Crear estilos personalizados para el PDF
    # Definimos cómo se verá el título y los mensajes
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=16,
        textColor='#2c3e50',  # Color oscuro
        spaceAfter=12,
        alignment=1  # 1 = centrado
    )

    user_style = ParagraphStyle(
        'UserMessage',
        parent=styles['Normal'],
        fontSize=11,
        textColor='#1e88e5',  # Color azul para usuario
        spaceAfter=6,
        leftIndent=20  # Indentar 20 puntos
    )

    assistant_style = ParagraphStyle(
        'AssistantMessage',
        parent=styles['Normal'],
        fontSize=11,
        textColor='#43a047',  # Color verde para asistente
        spaceAfter=6,
        leftIndent=20
    )

    # PASO 5️⃣: Agregar contenido al PDF
    
    # Título
    story.append(Paragraph("Reporte de Sesión - Asistente de Habilidades para la Vida", title_style))
    story.append(Spacer(1, 0.2*inch))  # Espacio de 0.2 pulgadas

    # Información de la sesión
    created_date = user_session["created_at"].strftime("%d/%m/%Y %H:%M:%S")
    story.append(Paragraph(f"<b>Fecha de sesión:</b> {created_date}", styles['Normal']))
    story.append(Paragraph(f"<b>ID de sesión:</b> {session_id}", styles['Normal']))
    story.append(Spacer(1, 0.3*inch))

    # Título de la conversación
    story.append(Paragraph("<b>Conversación:</b>", styles['Heading2']))
    story.append(Spacer(1, 0.1*inch))

    # PASO 6️⃣: Agregar cada mensaje del historial
    # Iteramos sobre todos los mensajes guardados
    for msg in messages:
        if msg["role"] == "user":
            # Mensaje del usuario en azul
            story.append(Paragraph(f"<b>Tú:</b> {msg['content']}", user_style))
        else:
            # Respuesta del asistente en verde
            story.append(Paragraph(f"<b>Asistente:</b> {msg['content']}", assistant_style))
        story.append(Spacer(1, 0.15*inch))  # Espacio entre mensajes

    # PASO 7️⃣: Construir el PDF
    # Esto toma toda la "story" y la convierte en un PDF
    doc.build(story)
    pdf_buffer.seek(0)  # Volver al inicio del archivo

    # PASO 8️⃣: Enviar el PDF al cliente
    # send_file() devuelve el archivo para descargar
    # download_name es el nombre del archivo que descargará el usuario
    return send_file(
        pdf_buffer,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"sesion_{session_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    )


@app.route("/sessions", methods=["GET"])
def get_sessions():
    """
    EXPLICACIÓN GENERAL:
    Devuelve información sobre la sesión actual del usuario.
    No necesita parámetros porque obtiene el session_id de la cookie.
    """
    
    # PASO 1️⃣: Obtener session_id de la cookie
    if 'user_id' not in session:
        return jsonify({"error": "No hay sesión activa"}), 400
    
    session_id = session['user_id']
    
    # PASO 2️⃣: Verificar que existe en la memoria
    if session_id not in sessions:
        return jsonify({"error": "Sesión no encontrada"}), 404
    
    user_session = sessions[session_id]
    
    # PASO 3️⃣: Devolver información de la sesión
    return jsonify({
        "id": session_id,
        "created_at": user_session["created_at"].isoformat(),
        "messages_count": len(user_session["messages"])
    })


@app.route("/session", methods=["GET"])
def get_session():
    """
    EXPLICACIÓN GENERAL:
    Devuelve todos los mensajes de la sesión actual del usuario.
    Similar a /sessions pero incluye el historial completo.
    """
    
    # PASO 1️⃣: Obtener session_id de la cookie
    if 'user_id' not in session:
        return jsonify({"error": "No hay sesión activa"}), 400
    
    session_id = session['user_id']
    
    # PASO 2️⃣: Verificar que existe
    if session_id not in sessions:
        return jsonify({"error": "Sesión no encontrada"}), 404
    
    user_session = sessions[session_id]
    
    # PASO 3️⃣: Devolver todos los detalles
    return jsonify({
        "id": session_id,
        "created_at": user_session["created_at"].isoformat(),
        "messages": user_session["messages"]
    })


if __name__ == "__main__":
    app.run(debug=True)
