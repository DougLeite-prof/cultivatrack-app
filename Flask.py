from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import base64

app = Flask(__name__)
CORS(app)  # Isso permite que outros domínios/portas acessem seu endpoint

# Defina os diretórios
UPLOAD_FOLDER = os.path.join(os.getcwd(), "Assets", "Bruta_Input")
ASSETS_FOLDER = os.path.join(os.getcwd(), "Assets")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/upload", methods=["POST"])
def upload_file():
    data = request.get_json()
    if not data:
        return jsonify({"status": "erro", "mensagem": "Dados insuficientes"}), 400

    filename = data.get("filename")
    file_data = data.get("data")  # Espera-se uma data URL (base64)

    if not filename or not file_data:
        return jsonify({"status": "erro", "mensagem": "Dados insuficientes"}), 400

    try:
        # O formato de file_data é algo como "data:image/png;base64,iVBORw0KGgo..."
        header, encoded = file_data.split(",", 1)
        file_bytes = base64.b64decode(encoded)
    except Exception as e:
        return jsonify({"status": "erro", "mensagem": f"Erro ao decodificar o arquivo: {str(e)}"}), 400

    destino = os.path.join(UPLOAD_FOLDER, filename)
    with open(destino, "wb") as f:
        f.write(file_bytes)

    return jsonify({"status": "ok", "mensagem": f"Arquivo {filename} salvo com sucesso."})

@app.route("/assets/<path:filename>")
def serve_asset(filename):
    """Serve arquivos da pasta Assets"""
    return send_from_directory(ASSETS_FOLDER, filename)

if __name__ == "__main__":
    app.run(port=5000, host="0.0.0.0", debug=True)