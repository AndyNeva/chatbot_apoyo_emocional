# 🌱 Chatbot de Habilidades para la Vida

Asistente de IA para apoyo emocional y desarrollo de habilidades personales usando OpenAI API y Flask.

---

## 📋 Requisitos

- Python 3.8+
- Cuenta de OpenAI con API Key
- pip (gestor de paquetes de Python)

---

## 🚀 Instalación

### 1. Clonar o descargar el proyecto

```bash
git clone https://github.com/tu-usuario/chatbot-habilidades.git
cd chatbot-habilidades
```

### 2. Crear un entorno virtual

```bash
# En Windows
python -m venv venv
venv\Scripts\activate

# En Mac/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 4. Configurar variables de entorno

Crea un archivo `.env` en la raíz del proyecto:

```
OPENAI_API_KEY=sk-proj-xxxxxxxxxxxxx
SECRET_KEY=tu-clave-secreta-aqui
```

**¿Cómo obtener OPENAI_API_KEY?**
1. Ve a [openai.com/api](https://openai.com/api)
2. Inicia sesión o crea una cuenta
3. Ve a "API keys"
4. Crea una nueva clave
5. Cópiala a `.env`

**¿Cómo generar SECRET_KEY?**
```bash
python -c "import secrets; print(secrets.token_hex(32))"
```
Copia el resultado a `.env`

### 5. Subir el PDF de principios

Coloca tu archivo `principios.pdf` en la carpeta raíz del proyecto.

---

## 🎯 Uso

### Ejecutar el servidor

```bash
python chatbot_habilidades_backend.py
```

Abrirá automáticamente en: `http://localhost:5000`

### Funcionalidades

- 💬 **Chat en vivo**: Habla con el asistente
- 📥 **Descargar sesión**: Exporta la conversación a PDF
- ℹ️ **Info de sesión**: Ver detalles de tu sesión actual
- 🗑️ **Nueva sesión**: Limpiar el chat

---

## 📁 Estructura del Proyecto

```
chatbot-habilidades/
├── chatbot_habilidades_backend.py    # Backend principal
├── templates/
│   └── chatbot_habilidades.html      # Frontend
├── principios.pdf                     # Base de conocimiento del asistente
├── .env                              # Variables secretas (NO COMPARTIR)
├── .gitignore                        # Qué NO subir a Git
├── requirements.txt                  # Dependencias
└── README.md                         # Este archivo
```

---

## 🔐 Seguridad

**IMPORTANTE:**
- ❌ NUNCA subas `.env` a GitHub (contiene claves secretas)
- ❌ NUNCA compartas tu OPENAI_API_KEY
- ✓ El `.gitignore` ya excluye `.env`

---

## 🛠️ Tecnologías

- **Backend**: Flask
- **IA**: OpenAI GPT-4o-mini
- **Frontend**: HTML5 + CSS3 + JavaScript
- **PDF**: ReportLab
- **Sesiones**: Flask Sessions (con cookies cifradas)

---

## 📝 Funciones principales

### `/chat` (POST)
- **Entrada**: `{"message": "tu mensaje"}`
- **Salida**: `{"reply": "respuesta del asistente", "session_id": "..."}`
- **Autenticación**: Automática por cookie

### `/export` (GET)
- **Función**: Descargar conversación en PDF
- **Autenticación**: Automática por cookie
- **Retorna**: Archivo PDF

### `/sessions` (GET)
- **Función**: Información de la sesión actual
- **Retorna**: `{"id": "...", "created_at": "...", "messages_count": N}`

### `/session` (GET)
- **Función**: Todos los mensajes de la sesión
- **Retorna**: Array de mensajes

---

## 🐛 Troubleshooting

### Error: "ModuleNotFoundError: No module named 'flask'"
```bash
pip install -r requirements.txt
```

### Error: "OPENAI_API_KEY not found"
- Verifica que `.env` existe en la carpeta correcta
- Verifica que el archivo tiene: `OPENAI_API_KEY=sk-proj-...`

### Error: "principios.pdf not found"
- Coloca el archivo `principios.pdf` en la raíz del proyecto

### La sesión se pierde al cerrar navegador
- Esto es normal, es un cache local del navegador
- El servidor guarda el historial en memoria

---

## 👥 Contribuir

¿Cambios que hacer?

1. Crea una rama: `git checkout -b mi-feature`
2. Haz cambios
3. Commit: `git commit -am "Descripción del cambio"`
4. Push: `git push origin mi-feature`
5. Crea un Pull Request en GitHub

---

## 📧 Contacto

Si tienes preguntas, crea un "Issue" en GitHub.

---

## 📄 Licencia

Este proyecto es para uso educativo dentro del grupo.

---

**Última actualización**: Enero 2026
