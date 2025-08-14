import os
import time
import threading
from datetime import datetime, timedelta, timezone
import cv2
import numpy as np
from PIL import Image

from astral import LocationInfo
from astral.sun import sun
import shutil
import flet as ft
from rembg import remove
from ultralytics import YOLO
import matplotlib
from typing import Tuple
import requests

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import io
import base64
from typing import Dict, Tuple, Optional, List
import http.server
import socketserver
import json
from urllib.parse import parse_qs, urlparse, quote, unquote
import socket
import requests_cache
import openmeteo_requests
from retry_requests import retry


# Constantes globais
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "Assets")
INPUT_FOLDER = os.path.join(ASSETS_DIR, "Bruta_Input")
OUTPUT_FOLDER = os.path.join(ASSETS_DIR, "Process_Output")
PLOTS_FOLDER = os.path.join(ASSETS_DIR, "Plots_Inferencia")
MODEL_PATH = os.path.join(ASSETS_DIR, "yolov8n-seg.pt")


# IP local para uso nos links
SERVER_IP = None

# Caminho do arquivo de debug (sobrescrito a cada clique em "Começar")
DEBUG_LOG_PATH = os.path.join(BASE_DIR, "debug_request.txt")
DEBUG_RISK_LOG_PATH = os.path.join(BASE_DIR, "debug_risk_48h.txt")

def init_debug_log(session_context: dict) -> None:
    try:
        with open(DEBUG_LOG_PATH, 'w', encoding='utf-8') as f:
            f.write("==== CultivaTrack Debug ====" + "\n")
            f.write(f"timestamp: {datetime.now().isoformat()}\n")
            f.write("contexto_inicial:\n")
            f.write(json.dumps(session_context, ensure_ascii=False, indent=2))
            f.write("\n")
    except Exception as e:
        print(f"[DEBUG LOG] Falha ao inicializar log: {e}")

def append_debug_log(section_title: str, data: Optional[dict] = None, note: Optional[str] = None) -> None:
    try:
        with open(DEBUG_LOG_PATH, 'a', encoding='utf-8') as f:
            f.write("\n--- " + section_title + " ---\n")
            if note:
                f.write(f"nota: {note}\n")
            if data is not None:
                try:
                    f.write(json.dumps(data, ensure_ascii=False, indent=2))
                except Exception:
                    f.write(str(data))
            f.write("\n")
    except Exception as e:
        print(f"[DEBUG LOG] Falha ao gravar seção '{section_title}': {e}")

def select_next_hours(hourly_list: List[Dict], hours: int = 48) -> List[Dict]:
    try:
        now_local = datetime.now().astimezone()
        future = []
        for entry in hourly_list:
            time_str = entry.get("time")
            if not time_str:
                continue
            try:
                entry_dt = datetime.fromisoformat(time_str)
                if entry_dt > now_local:
                    future.append(entry)
            except Exception:
                continue
        return future[:hours]
    except Exception:
        # Fallback: retorna os primeiros 'hours' se algo falhar
        return hourly_list[:hours]

def write_risk_48h_debug() -> None:
    try:
        clima_prev = APP_STATE.get("clima_previsao", {})
        hourly = clima_prev.get("timelines", {}).get("hourly", []) if isinstance(clima_prev, dict) else []
        selecionados = select_next_hours(hourly, 48)
        detalhes = []
        risco_counts = {"Risco Baixo": 0, "Risco Moderado": 0, "Risco Elevado": 0, "Risco Alto": 0}
        for h in selecionados:
            try:
                t = float(h.get("values", {}).get("temperature"))
                u = float(h.get("values", {}).get("humidity"))
            except Exception:
                t = None
                u = None
            if t is None or u is None:
                classificacao = "Desconhecido"
            else:
                if (t < 20 or u < 80):
                    classificacao = "Risco Baixo"
                elif (20 <= t < 25 and 80 <= u < 90):
                    classificacao = "Risco Moderado"
                elif ((20 <= t < 25 and u >= 90) or (t >= 25 and 80 <= u < 90)):
                    classificacao = "Risco Elevado"
                elif (t >= 25 and u >= 90):
                    classificacao = "Risco Alto"
                else:
                    classificacao = "Risco Baixo"
            if classificacao in risco_counts:
                risco_counts[classificacao] += 1
            valores = h.get("values", {})
            detalhes.append({
                "time": h.get("time"),
                "temperature": valores.get("temperature"),
                "humidity": valores.get("humidity"),
                "precipitationProbability": valores.get("precipitationProbability"),
                "windSpeed_ms": valores.get("windSpeed"),
                "windSpeed_kmh": (float(valores.get("windSpeed")) * 3.6) if isinstance(valores.get("windSpeed"), (int, float)) else None,
                "weatherCode": valores.get("weatherCode"),
                "classificacao": classificacao
            })
        with open(DEBUG_RISK_LOG_PATH, 'w', encoding='utf-8') as f:
            f.write("==== CultivaTrack Debug Risco 48h ====" + "\n")
            f.write(f"timestamp: {datetime.now().isoformat()}\n")
            f.write(f"cidade: {APP_STATE.get('cidade_selecionada')}\n")
            f.write("resumo_classificacao:\n")
            f.write(json.dumps(risco_counts, ensure_ascii=False, indent=2) + "\n")
            f.write("dados_horarios:\n")
            f.write(json.dumps(detalhes, ensure_ascii=False, indent=2) + "\n")
    except Exception as e:
        print(f"[DEBUG RISK] Falha ao gerar debug de risco 48h: {e}")

# Configurações de ROI
ROI_WIDTH, ROI_HEIGHT = 1500, 2800
TARGET_SIZE = (640, 640)

# Dicionário de códigos climáticos (Open‑Meteo)
WEATHER_CODES = {
    0: "Céu limpo",
    1: "Predominantemente claro",
    2: "Parcialmente nublado",
    3: "Nublado",
    45: "Nevoeiro",
    48: "Nevoeiro com geada",
    51: "Garoa leve",
    53: "Garoa moderada",
    55: "Garoa intensa",
    56: "Garoa congelante leve",
    57: "Garoa congelante intensa",
    61: "Chuva leve",
    63: "Chuva moderada",
    65: "Chuva forte",
    66: "Chuva congelante leve",
    67: "Chuva congelante forte",
    71: "Neve leve",
    73: "Neve moderada",
    75: "Neve forte",
    77: "Grãos de neve",
    80: "Aguaceiros de chuva leves",
    81: "Aguaceiros de chuva moderados",
    82: "Aguaceiros de chuva fortes",
    85: "Aguaceiros de neve leves",
    86: "Aguaceiros de neve fortes",
    95: "Trovoada leve ou moderada",
    96: "Trovoada com granizo leve",
    99: "Trovoada com granizo forte"
}

# Config Open‑Meteo
OPENMETEO_TIMEZONE = "America/Sao_Paulo"
_cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
_retry_session = retry(_cache_session, retries=5, backoff_factor=0.2)
_openmeteo_client = openmeteo_requests.Client(session=_retry_session)

def _adjust_wind_speed_10m_to_2m(wind_speed_10m_ms: float, roughness_length_m: float = 0.03) -> float:
    # Lei logarítmica neutra: u(z) = u(zr) * ln(z/z0) / ln(zr/z0)
    try:
        if wind_speed_10m_ms is None:
            return None
        numerator = np.log(2.0 / roughness_length_m)
        denominator = np.log(10.0 / roughness_length_m)
        factor = numerator / denominator
        return float(wind_speed_10m_ms * factor)
    except Exception:
        return float(wind_speed_10m_ms)

# Coordenadas das cidades
CITY_COORDINATES = {
    "Aracaju/SE": {"lat": -10.9475, "lon": -37.0731},
    "Itabaiana/SE": {"lat": -10.2357, "lon": -37.4261},
    "Lagarto/SE": {"lat": -10.9145, "lon": -37.6639},
}

# Dicionário global para estado compartilhado
APP_STATE = {}


# Servidor HTTP para uploads e arquivos estáticos
class CustomHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    def do_POST(self):
        print(f"Recebendo POST para {self.path}")
        if self.path == '/upload':
            try:
                content_length = int(self.headers['Content-Length'])
                post_data = self.rfile.read(content_length)
                data = json.loads(post_data.decode('utf-8'))

                filename = data['filename']
                image_data = data['data'].split(',')[1]  # Remove o cabeçalho do data URL

                # Salva a imagem no diretório de entrada
                os.makedirs(INPUT_FOLDER, exist_ok=True)
                with open(os.path.join(INPUT_FOLDER, filename), 'wb') as f:
                    f.write(base64.b64decode(image_data))

                print(f"Arquivo {filename} salvo com sucesso em {INPUT_FOLDER}")

                # Responde com sucesso
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps({'success': True, 'mensagem': 'Arquivo enviado com sucesso!'}).encode())
            except Exception as e:
                print(f"Erro no upload: {str(e)}")
                self.send_response(500)
                self.send_header('Content-type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps({'success': False, 'mensagem': f'Erro: {str(e)}'}).encode())
        else:
            self.send_error(404)

    def do_GET(self):
        print(f"Recebendo GET para {self.path}")
        # Serve o arquivo solicitado
        if self.path == '/':
            self.path = '/index.html'

        file_path = None

        # Normaliza e decodifica a URL (lida com espaços e acentos)
        requested_path = unquote(self.path)
        if requested_path.startswith('/'):
            requested_path = requested_path[1:]

        # Permite usar prefixo "assets/" ou "Assets/" na URL mapeando para a pasta Assets do projeto
        normalized_path = requested_path
        if normalized_path.lower().startswith('assets/'):
            normalized_path = normalized_path.split('/', 1)[1]

        # Tenta encontrar o arquivo no diretório atual
        current_path = os.path.join(os.getcwd(), normalized_path)
        if os.path.exists(current_path):
            file_path = current_path
        else:
            # Se não encontrar, tenta no diretório Assets
            assets_path = os.path.join(ASSETS_DIR, normalized_path)
            if os.path.exists(assets_path):
                file_path = assets_path

        if file_path:
            print(f"Servindo arquivo: {file_path}")
            # Adiciona cabeçalhos CORS para permitir acesso de outros domínios
            self.send_response(200)
            if self.path.endswith('.html'):
                self.send_header('Content-type', 'text/html')
            elif self.path.endswith('.css'):
                self.send_header('Content-type', 'text/css')
            elif self.path.endswith('.js'):
                self.send_header('Content-type', 'application/javascript')
            elif self.path.endswith('.jpg') or self.path.endswith('.jpeg'):
                self.send_header('Content-type', 'image/jpeg')
            elif self.path.endswith('.png'):
                self.send_header('Content-type', 'image/png')
            elif self.path.endswith('.pdf'):
                self.send_header('Content-type', 'application/pdf')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()

            # Serve o arquivo
            with open(file_path, 'rb') as file:
                self.wfile.write(file.read())
        else:
            print(f"Arquivo não encontrado: {self.path}")
            self.send_error(404)

    def log_message(self, format, *args):
        print(f"[{self.log_date_time_string()}] {format % args}")


def get_local_ip():
    # IP fixo da máquina atual - atualize conforme necessário
    ip_fixo = "192.168.1.102"  # Substitua pelo seu IP atual

    # Verifica se o IP fixo é acessível
    try:
        socket.inet_aton(ip_fixo)
        return ip_fixo
    except:
        # Fallback para detecção automática
        try:
            # Cria um socket para determinar o IP local
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except:
            return "127.0.0.1"  # Fallback para localhost


def start_http_server():
    # Inicia o servidor HTTP na porta 5050
    handler = CustomHTTPRequestHandler
    httpd = socketserver.TCPServer(("0.0.0.0", 5050), handler)
    print(f"Servidor HTTP iniciado em http://{get_local_ip()}:5050")
    httpd.serve_forever()


# Obtém o IP local e armazena na variável global
SERVER_IP = get_local_ip()

# Inicia o servidor HTTP em uma thread separada
threading.Thread(target=start_http_server, daemon=True).start()


# Funções de pré-processamento e cálculo de severidade
def preprocess_image(image_path: str, output_path: str) -> None:
    print("[DEBUG] preprocess_image:", image_path, "->", output_path)
    img = cv2.imread(image_path)
    if img is None:
        print(f"Erro ao carregar a imagem: {image_path}")
        return
    h, w = img.shape[:2]
    center_x, center_y = w // 2, h // 2
    roi = img[center_y - ROI_HEIGHT // 2:center_y + ROI_HEIGHT // 2,
          center_x - ROI_WIDTH // 2:center_x + ROI_WIDTH // 2]
    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(roi_rgb)
    try:
        output_img = remove(pil_img)
        try:
            orientation = pil_img.getexif().get(274, 1) if hasattr(pil_img, "getexif") and pil_img.getexif() else 1
        except Exception:
            orientation = 1
    except Exception as e:
        print(f"Erro ao remover o fundo: {e}")
        # Se a remoção do fundo falhar, não há como continuar o processamento
        orientation = 1
        return
    # Garantir que output_img seja PIL.Image
    if isinstance(output_img, bytes):
        from io import BytesIO
        output_img = Image.open(BytesIO(output_img))
    elif isinstance(output_img, np.ndarray):
        output_img = Image.fromarray(output_img)
    # Garantir fundo branco ao salvar
    output_img = output_img.convert("RGBA")
    background = Image.new("RGBA", output_img.size, (255, 255, 255, 255))
    composited = Image.alpha_composite(background, output_img)
    composited = composited.convert("RGB")
    composited = composited.resize(TARGET_SIZE)
    composited.save(output_path)
    print("[DEBUG] Salvando imagem processada em:", output_path)
    print("[DEBUG] Imagem salva:", os.path.exists(output_path))

def pre_processamento() -> None:
    print("[DEBUG] Iniciando pré-processamento")
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    for filename in os.listdir(INPUT_FOLDER):
        print("[DEBUG] Processando:", filename)
        if filename.lower().endswith((".jpg", ".png")):
            preprocess_image(os.path.join(INPUT_FOLDER, filename), os.path.join(OUTPUT_FOLDER, filename))
    print("[DEBUG] Pré-processamento finalizado")


def limpar_pastas() -> None:
    folders = [INPUT_FOLDER, PLOTS_FOLDER, OUTPUT_FOLDER]
    for folder in folders:
        if os.path.exists(folder):
            for item in os.listdir(folder):
                path = os.path.join(folder, item)
                try:
                    shutil.rmtree(path) if os.path.isdir(path) else os.unlink(path)
                except Exception as e:
                    print(f"Erro ao deletar {path}. Razão: {e}")


def calcular_severidade() -> float:
    os.makedirs(PLOTS_FOLDER, exist_ok=True)
    model = YOLO(MODEL_PATH)
    severidade_dict = {}
    for filename in os.listdir(OUTPUT_FOLDER):
        if not filename.lower().endswith((".jpg", ".png")):
            continue
        image_path = os.path.join(OUTPUT_FOLDER, filename)
        img = cv2.imread(image_path)
        if img is None:
            print(f"Erro ao carregar a imagem: {image_path}")
            continue
        start_time = time.time()
        results = model.predict(img, conf=0.6)
        inference_time = time.time() - start_time
        combined_mask = np.zeros_like(img[:, :, 0], dtype=np.float32)
        for result in results:
            if result.masks is not None:
                for mask in result.masks.data:
                    combined_mask += mask.cpu().numpy()
        combined_mask = (combined_mask > 0).astype(np.uint8) * 255

        # Encontrar contornos das lesões na máscara combinada
        lesion_contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Criar máscara vermelha para o overlay
        red_mask = np.zeros_like(img)
        red_mask[:, :, 2] = combined_mask

        # Criar overlay com a máscara vermelha (lesões)
        overlay = cv2.addWeighted(img, 0.7, red_mask, 0.3, 0)

        # Desenhar contornos das lesões em azul para melhor visualização
        cv2.drawContours(overlay, lesion_contours, -1, (255, 255, 0),
                         1)  # Amarelo brilhante para os contornos, espessura alterada para 5

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = np.ones((5, 5), np.uint8)
        dilated = cv2.erode(thresh, kernel, iterations=1)
        contours = sorted(cv2.findContours(dilated, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea,
                          reverse=True)
        leaf_contour = contours[1] if len(contours) >= 2 else contours[0] if contours else None
        if leaf_contour is None:
            print(f"Nenhum contorno válido encontrado na imagem: {filename}")
            continue
        area_folha = cv2.contourArea(leaf_contour)
        if area_folha == 0:
            print(f"Área da folha inválida na imagem: {filename}")
            continue
        lesion_area = np.sum(combined_mask == 255)
        severity = (lesion_area / area_folha * 100)
        severidade_dict[filename[:16]] = round(severity, 2)
        cv2.drawContours(overlay, [leaf_contour], -1, (0, 255, 255), 2)
        cv2.putText(overlay, f"Severidade: {severity:.2f}%", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        plot_path = os.path.join(PLOTS_FOLDER, f"{os.path.splitext(filename)[0]}_inferencia.jpg")
        cv2.imwrite(plot_path, overlay)
        print(f"Plot salvo em: {plot_path}")
    severidade_media = sum(severidade_dict.values()) / len(severidade_dict) if severidade_dict else 0.0
    print(f"Média das severidades previstas: {severidade_media:.2f}%")
    return severidade_media


# Funções de API e dados climáticos
def fetch_api_data(url: str) -> Optional[Dict]:
    if 'forecast' in url:
        print(f"[DEBUG][FORECAST] Fazendo requisição para: {url}")
    else:
        print(f"[DEBUG] Fazendo requisição para: {url}")
    try:
        response = requests.get(url, headers={"accept": "application/json"}, timeout=10)
        if 'forecast' in url:
            print(f"[DEBUG][FORECAST] Status code: {response.status_code}")
            print(f"[DEBUG][FORECAST] Resposta: {response.text}")
        else:
            print(f"[DEBUG] Status code: {response.status_code}")
            print(f"[DEBUG] Resposta: {response.text}")
        response.raise_for_status()
        return response.json()
    except requests.RequestException as e:
        if 'forecast' in url:
            print(f"[DEBUG][FORECAST] Erro na requisição à API: {e}")
        else:
            print(f"Erro na requisição à API: {e}")
        import traceback
        traceback.print_exc()
        return None


def _build_time_series(start_unix: int, end_unix: int, interval_seconds: int, tz_offset: int) -> List[str]:
    times = []
    for ts in range(int(start_unix), int(end_unix), int(interval_seconds)):
        dt = datetime.fromtimestamp(ts, timezone(timedelta(seconds=tz_offset)))
        times.append(dt.isoformat())
    return times


def get_weather_data(lat: float, lon: float) -> Optional[Dict]:
    # Realtime derivado do primeiro passo horário da previsão do dia (timezone local)
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "precipitation_probability",
            "wind_speed_10m",
            "weather_code"
        ],
        "timezone": OPENMETEO_TIMEZONE,
        # Força unidade de velocidade do vento em m/s para evitar conversões duplicadas
        "windspeed_unit": "ms",
        "past_days": 0,
        "forecast_days": 1
    }
    append_debug_log(
        "request.get_weather_data",
        data={"url": url, "params": params},
        note="Consulta dados atuais (derivados do primeiro passo horário)"
    )
    responses = _openmeteo_client.weather_api(url, params=params)
    if not responses:
        append_debug_log("response.get_weather_data", data=None, note="Sem respostas da API")
        return None
    response = responses[0]
    hourly = response.Hourly()
    tz_offset = response.UtcOffsetSeconds()
    # Index da hora atual na grade
    start = hourly.Time()
    end = hourly.TimeEnd()
    interval = hourly.Interval()
    times = _build_time_series(start, end, interval, tz_offset)
    now_local = datetime.now(timezone(timedelta(seconds=tz_offset)))
    # Encontrar o índice da hora atual comparando diretamente com a série temporal
    try:
        parsed_times = [datetime.fromisoformat(t) for t in times]
        idx_candidates = [i for i, t in enumerate(parsed_times) if t <= now_local]
        idx = idx_candidates[-1] if idx_candidates else 0
    except Exception:
        # Fallback para o cálculo por diferença caso ocorra algum erro de parsing
        idx = max(0, min(len(times) - 1, int((now_local - datetime.fromtimestamp(start, timezone(timedelta(seconds=tz_offset)))).total_seconds() // interval)))
    temperature = round(float(hourly.Variables(0).ValuesAsNumpy()[idx]), 1)
    humidity = round(float(hourly.Variables(1).ValuesAsNumpy()[idx]), 1)
    precip_prob = round(float(hourly.Variables(2).ValuesAsNumpy()[idx]), 1) if hourly.VariablesLength() > 2 else 0.0
    wind10 = float(hourly.Variables(3).ValuesAsNumpy()[idx])
    weather_code = int(hourly.Variables(4).ValuesAsNumpy()[idx])
    wind2 = _adjust_wind_speed_10m_to_2m(wind10)
    append_debug_log(
        "response.get_weather_data",
        data={
            "timezone_offset_seconds": int(tz_offset),
            "times_count": len(times),
            "index_usado": int(idx),
            "fonte_dos_campos": {
                "temperature": "Hourly.Variables(0)[idx]",
                "humidity": "Hourly.Variables(1)[idx]",
                "precipitationProbability": "Hourly.Variables(2)[idx]",
                "windSpeed": "Hourly.Variables(3)[idx] -> ajustado 10m->2m",
                "weatherCode": "Hourly.Variables(4)[idx]"
            },
            "valores_extraidos": {
                "temperature": temperature,
                "humidity": humidity,
                "precipitationProbability": precip_prob,
                "windSpeed_2m_ms": wind2,
                "weatherCode": weather_code
            }
        },
        note="Campos extraídos e origem dentro da resposta"
    )
    # Normalizar para formato esperado pelo app
    return {
        "data": {
            "values": {
                "temperature": temperature,
                "humidity": humidity,
                "precipitationProbability": precip_prob,
                "windSpeed": wind2,  # m/s a 2m
                "weatherCode": weather_code
            }
        }
    }


def get_weather_data_prev(lat: float, lon: float) -> Optional[Dict]:
    # Previsão horária para próximas 48 horas, timezone local
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "precipitation_probability",
            "wind_speed_10m",
            "weather_code"
        ],
        "timezone": OPENMETEO_TIMEZONE,
        # Força unidade de velocidade do vento em m/s
        "windspeed_unit": "ms",
        "forecast_days": 3
    }
    append_debug_log(
        "request.get_weather_data_prev",
        data={"url": url, "params": params},
        note="Consulta previsão horária para as próximas 48-72h"
    )
    responses = _openmeteo_client.weather_api(url, params=params)
    if not responses:
        append_debug_log("response.get_weather_data_prev", data=None, note="Sem respostas da API")
        return None
    response = responses[0]
    hourly = response.Hourly()
    tz_offset = response.UtcOffsetSeconds()
    start = hourly.Time()
    end = hourly.TimeEnd()
    interval = hourly.Interval()
    times = _build_time_series(start, end, interval, tz_offset)
    temp = hourly.Variables(0).ValuesAsNumpy()
    rh = hourly.Variables(1).ValuesAsNumpy()
    pp = hourly.Variables(2).ValuesAsNumpy() if hourly.VariablesLength() > 2 else np.zeros_like(temp)
    wind10 = hourly.Variables(3).ValuesAsNumpy()
    wcode = hourly.Variables(4).ValuesAsNumpy()
    timeline = []
    for i in range(len(times)):
            timeline.append({
                "time": times[i],
                "values": {
                    "temperature": round(float(temp[i]), 1),
                    "humidity": round(float(rh[i]), 1),
                    "precipitationProbability": round(float(pp[i]), 1),
                    "windSpeed": float(_adjust_wind_speed_10m_to_2m(float(wind10[i]))),
                    "weatherCode": int(wcode[i])
                }
            })
    append_debug_log(
        "response.get_weather_data_prev",
        data={
            "timezone_offset_seconds": int(tz_offset),
            "times_count": len(times),
            "exemplo_inicial": timeline[:3],
            "exemplo_final": timeline[-3:] if len(timeline) >= 3 else timeline
        },
        note="Timeline construída e exemplos de registros"
    )
    return {"timelines": {"hourly": timeline}}


def get_weather_history(lat: float, lon: float) -> Optional[Dict]:
    # Histórico recente com ET0 diário e horário usando past_days e hora atual
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ["et0_fao_evapotranspiration"],
        "daily": ["et0_fao_evapotranspiration"],
        "timezone": OPENMETEO_TIMEZONE,
        # Garante consistência das horas retornadas
        "past_days": 1,
        "forecast_days": 1
    }
    append_debug_log(
        "request.get_weather_history",
        data={"url": url, "params": params},
        note="Consulta histórico recente de ET0 diário e horário"
    )
    responses = _openmeteo_client.weather_api(url, params=params)
    if not responses:
        append_debug_log("response.get_weather_history", data=None, note="Sem respostas da API")
        return None
    response = responses[0]
    tz_offset = response.UtcOffsetSeconds()
    # Daily
    daily = response.Daily()
    daily_values = daily.Variables(0).ValuesAsNumpy()
    evap_daily = float(daily_values[0]) if len(daily_values) > 0 else None
    # Hourly
    hourly = response.Hourly()
    start = hourly.Time()
    end = hourly.TimeEnd()
    interval = hourly.Interval()
    times = _build_time_series(start, end, interval, tz_offset)
    et0_hourly = hourly.Variables(0).ValuesAsNumpy()
    # seleciona valor referente ao horário local mais recente
    now_local = datetime.now(timezone(timedelta(seconds=tz_offset)))
    try:
        parsed_times = [datetime.fromisoformat(t) for t in times]
        idx_candidates = [i for i, t in enumerate(parsed_times) if t <= now_local]
        idx_now = idx_candidates[-1] if idx_candidates else 0
    except Exception:
        idx_now = len(et0_hourly) - 1 if len(et0_hourly) else 0
    append_debug_log(
        "response.get_weather_history",
        data={
            "timezone_offset_seconds": int(tz_offset),
            "daily_count": int(len(daily_values) if daily_values is not None else 0),
            "hourly_count": int(len(et0_hourly) if et0_hourly is not None else 0),
            "index_atual": int(idx_now),
            "fonte_dos_campos": {
                "evapotranspirationSum": "Daily.Variables(0)[0]",
                "evapotranspiration(hourly)": "Hourly.Variables(0)[i]"
            },
            "exemplos_hourly": [
                {"time": times[i], "value": float(et0_hourly[i])} for i in (
                    list(range(0, min(2, len(et0_hourly)))) +
                    ([len(et0_hourly) - 1] if len(et0_hourly) else [])
                ) if i < len(times)
            ]
        },
        note="Resumo de daily/hourly e índice usado para o valor atual"
    )
    # Normalizar para formato antigo
    return {
        "timelines": {
            "daily": [{"values": {"evapotranspirationSum": evap_daily}}],
            "hourly": [{"time": times[i], "values": {"evapotranspiration": float(et0_hourly[i])}} for i in range(len(times))],
            "current": {"time": times[idx_now] if times else None, "value": float(et0_hourly[idx_now]) if len(et0_hourly) else None}
        }
    }


def get_sun_times(lat: float, lon: float) -> Tuple[datetime, datetime]:
    # Usando astral para calcular o nascer e pôr do sol
    cidade = LocationInfo(latitude=lat, longitude=lon)
    tz = datetime.now().astimezone().tzinfo or timezone.utc
    s = sun(cidade.observer, date=datetime.now().date(), tzinfo=tz)
    sunrise = s['sunrise']
    sunset = s['sunset']
    return sunrise, sunset


# Interface gráfica
def create_dropdown(label: str, options: List[str], style: Dict) -> ft.Dropdown:
    return ft.Dropdown(label=label, options=[ft.dropdown.Option(opt) for opt in options], **style)


def generate_risk_graph(classificacao_list: List[str]) -> str:
    risk_map = {"Risco Baixo": 1, "Risco Moderado": 2, "Risco Elevado": 3, "Risco Alto": 4}
    risk_values = [risk_map[r] for r in classificacao_list]
    x_values = list(range(len(risk_values)))
    tz_brasilia = timezone(timedelta(hours=-3))
    start_time = datetime.now(tz_brasilia)
    labels = [(start_time + timedelta(hours=i + 1)).strftime("%H") for i in range(len(risk_values))]
    tick_positions = x_values[::3]
    tick_labels = labels[::3]
    plt.figure(figsize=(8, 5))
    for (low, high, color) in [(0.5, 1.5, '#4CAF50'), (1.5, 2.5, '#FFCA28'), (2.5, 3.5, '#FF5722'),
                               (3.5, 4.5, '#D32F2F')]:
        plt.axhspan(low, high, facecolor=color, alpha=0.4)
    bar_colors = ['#4CAF50' if v == 1 else '#FFCA28' if v == 2 else '#FF5722' if v == 3 else '#D32F2F' for v in
                  risk_values]
    plt.bar(x_values, risk_values, color=bar_colors, width=0.7, alpha=0.8, edgecolor='#1976D2', linewidth=1)
    plt.xlabel("Hora Local", fontsize=14, fontweight='bold', color='#424242')
    plt.title("Gráfico de Risco Climático para Cercosporiose", fontsize=16, fontweight='bold', color='#2E7D32')
    plt.yticks([1, 2, 3, 4], ["Baixo", "Moderado", "Elevado", "Alto"], fontsize=12, color='#424242')
    plt.xticks(tick_positions, tick_labels, fontsize=12, color='#424242')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150)
    plt.close()
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"


def main(page: ft.Page):
    # Não usar page.session nem atributos dinâmicos
    # Estado global em APP_STATE, estado local em variáveis locais
    APP_STATE["cidade_selecionada"] = None
    APP_STATE["cultura_selecionada"] = None
    APP_STATE["num_folhas_recomendadas"] = None
    APP_STATE["weather_data"] = None
    APP_STATE["clima_previsao"] = None
    APP_STATE["risco_predominante"] = None
    APP_STATE["classificacao_list"] = None

    # Removido: page.assets_dir = ASSETS_DIR (atributo desconhecido para Page)
    page.theme = ft.Theme(
        color_scheme=ft.ColorScheme(
            primary="#4CAF50",
            primary_container="#C8E6C9",
            on_primary=ft.Colors.WHITE,
            secondary="#FF9800",
            on_secondary=ft.Colors.WHITE,
            surface="#F5F5F5",
            background="#E8F5E9",
        ),
        font_family="Roboto"
    )
    page.bgcolor = "#E8F5E9"

    container_style = {
        "padding": 25,
        "bgcolor": ft.Colors.WHITE,
        "border_radius": 20,
        "shadow": ft.BoxShadow(blur_radius=20, spread_radius=2, color=ft.Colors.with_opacity(0.2, ft.Colors.BLACK),
                               offset=ft.Offset(0, 5))
    }
    dropdown_style = {
        "border_radius": 15,
        "bgcolor": "#F1F8E9",
        "border_color": "#81C784",
        "text_size": 18,
        "content_padding": 20,
        "focused_border_color": "#4CAF50",
        "width": 380
    }
    button_style = ft.ButtonStyle(
        shape=ft.RoundedRectangleBorder(radius=15),
        padding=25,
        bgcolor="#4CAF50",
        color=ft.Colors.WHITE,
        elevation=8,
        animation_duration=300
    )

    header = ft.Row(
        controls=[
            ft.Icon(ft.Icons.ECO_ROUNDED, color="#2E7D32", size=40),
            ft.Text("CultivaTrack", size=32, weight=ft.FontWeight.BOLD, color="#2E7D32", font_family="Roboto")
        ],
        alignment=ft.MainAxisAlignment.CENTER,
        spacing=15
    )

    dropdown_cultura = create_dropdown("Selecione a Cultura", ["Pimenta"], dropdown_style)
    dropdown_doenca = create_dropdown("Selecione a Doença", ["Cercosporiose"], dropdown_style)
    dropdown_cidade = create_dropdown("Selecione a Cidade", list(CITY_COORDINATES.keys()), dropdown_style)

    button_ok = ft.ElevatedButton(
        "Começar",
        disabled=True,
        style=button_style,
        content=ft.Row(
            controls=[ft.Icon(ft.Icons.ARROW_FORWARD_ROUNDED, size=20), ft.Text("Começar", size=18)],
            alignment=ft.MainAxisAlignment.CENTER,
            spacing=10
        )
    )

    alerta_texto = ft.Container(
        content=ft.Row(
            controls=[
                ft.Icon(ft.Icons.INFO_ROUNDED, color="#FFB300", size=20),
                ft.Text(
                    "As recomendações pressupõem cultivo em boas condições nutricionais.",
                    size=14,
                    color="#424242",
                    width=280,
                    text_align=ft.TextAlign.LEFT
                )
            ],
            alignment=ft.MainAxisAlignment.CENTER,
            spacing=10
        ),
        padding=20,
        border_radius=15,
        bgcolor="#FFF8E1",
        border=ft.border.all(2, "#FFECB3")
    )

    def on_ok_click(e):
        page.clean()
        page.add(ft.Container(
            content=ft.Column(
                controls=[
                    ft.ProgressRing(width=80, height=80, color="#4CAF50"),
                    ft.Text("Obtendo dados de clima...", size=22, color="#2E7D32")
                ],
                alignment=ft.MainAxisAlignment.CENTER,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER
            ),
            alignment=ft.alignment.center,
            expand=True
        ))
        page.update()
        cidade = dropdown_cidade.value if dropdown_cidade.value is not None else ""
        cultura = dropdown_cultura.value if dropdown_cultura.value is not None else ""
        def thread_func():
            time.sleep(2)
            page.clean()
            mostrar_nova_tela(cidade, cultura)
            page.update()
        threading.Thread(target=thread_func, daemon=True).start()

    button_ok.on_click = on_ok_click

    def mostrar_tela_avaliar_severidade(e):
        limpar_pastas()
        page.clean()
        header_avalia = ft.Row(
            controls=[
                ft.Icon(ft.Icons.SEARCH, size=40, color="white"),
                ft.Text("Avaliar Severidade com IA", size=26, weight=ft.FontWeight.BOLD, color="#1976D2")
            ],
            alignment=ft.MainAxisAlignment.CENTER,
            spacing=15
        )

        row_cult_unit = ft.Row(
            controls=[
                ft.TextField(label="Tamanho do cultivo", hint_text="Digite o valor", width=150, bgcolor="#F1F8E9",
                             border_color="#81C784"),
                ft.Dropdown(label="Unidade", options=[ft.dropdown.Option("ha"), ft.dropdown.Option("tarefas")],
                            value="ha", width=150, bgcolor="#F1F8E9", border_color="#81C784")
            ],
            alignment=ft.MainAxisAlignment.CENTER,
            spacing=15
        )

        def calcular_amostragem(e):
            try:
                value = float(row_cult_unit.controls[0].__getattribute__("value"))
                unit = row_cult_unit.controls[1].__getattribute__("value")
                ha = value if unit == "ha" else value / 3.3
                num_plantas = round((ha * 26) / 0.5)
                num_folhas = num_plantas * 3

                # Armazenar o número de folhas recomendadas para verificação posterior
                APP_STATE["num_folhas_recomendadas"] = num_folhas

                # Limpar controles existentes
                resultado_container.content = ft.Column(controls=[])

                # Adicionar texto com informações
                resultado_container.content.controls.append(
                    ft.Text(
                        f"Para {value} {unit}:\n\n• Total de plantas a amostrar: {num_plantas}\n• Total de folhas a coletar: {num_folhas}",
                        size=16,
                        color="#424242",
                        weight=ft.FontWeight.BOLD
                    )
                )

                # Adicionar instruções de coleta
                resultado_container.content.controls.append(
                    ft.Text(
                        "Como coletar:\n\n1. Caminhe em padrão diagonal pela plantação conforme a ilustração abaixo.",
                        size=16,
                        color="#424242"
                    )
                )

                # Adicionar ilustração do padrão diagonal
                resultado_container.content.controls.append(
                    ft.Container(
                        content=ft.Image(
                            src=f"http://{SERVER_IP}:5050/{quote('ilustracao diagonal.jpg')}",
                            width=350,
                            height=220,
                            fit=ft.ImageFit.CONTAIN,
                            border_radius=10
                        ),
                        alignment=ft.alignment.center,
                        margin=ft.margin.only(top=10, bottom=10)
                    )
                )

                # Adicionar instruções sobre os terços da planta
                resultado_container.content.controls.append(
                    ft.Text(
                        "2. Para cada planta, colete 3 folhas em alturas diferentes (baixo, médio e alto) conforme a ilustração abaixo.",
                        size=16,
                        color="#424242"
                    )
                )

                # Adicionar ilustração dos terços da planta
                resultado_container.content.controls.append(
                    ft.Container(
                        content=ft.Image(
                            src=f"http://{SERVER_IP}:5050/{quote('terços da planta.jpg')}",
                            width=350,
                            height=220,
                            fit=ft.ImageFit.CONTAIN,
                            border_radius=10
                        ),
                        alignment=ft.alignment.center,
                        margin=ft.margin.only(top=10, bottom=10)
                    )
                )

                # Adicionar dicas finais
                resultado_container.content.controls.append(
                    ft.Text(
                        "Dicas importantes:\n• Distribua os pontos de coleta uniformemente.\n• Evite coletar apenas nas bordas da plantação.",
                        size=16,
                        color="#424242"
                    )
                )

                # Atualizar visibilidade do container
                resultado_container.visible = True

                # Habilitar o botão de upload após o cálculo da amostragem
                btn_upload.disabled = False

            except ValueError:
                # Exibir mensagem de erro
                resultado_container.content = ft.Column(
                    controls=[
                        ft.Text(
                            "Valor inválido. Por favor, digite um número válido.",
                            size=16,
                            color="#D32F2F"
                        )
                    ]
                )
                resultado_container.visible = True

                # Manter o botão de upload desabilitado em caso de erro
                btn_upload.disabled = True

            page.update()

        btn_calcular = ft.ElevatedButton(
            "Calcular Amostragem",
            on_click=calcular_amostragem,
            width=280,
            bgcolor="#4CAF50",
            color=ft.Colors.WHITE,
            style=button_style,
            content=ft.Row(
                controls=[ft.Icon(ft.Icons.CALCULATE, size=20, color="white"), ft.Text("Calcular Amostragem", size=18)],
                alignment=ft.MainAxisAlignment.CENTER,
                spacing=10
            )
        )

        # Container para exibir o resultado com as ilustrações
        resultado_container = ft.Container(
            content=ft.Column(
                controls=[],
                alignment=ft.MainAxisAlignment.CENTER,
                horizontal_alignment=ft.CrossAxisAlignment.START,
                spacing=15
            ),
            padding=25,
            bgcolor="#F1F8E9",
            border_radius=20,
            width=400,
            visible=False,
            shadow=ft.BoxShadow(blur_radius=15, spread_radius=1, color=ft.Colors.with_opacity(0.2, ft.Colors.BLACK))
        )

        container_amostragem = ft.Container(
            content=ft.Column(
                controls=[row_cult_unit, btn_calcular],
                alignment=ft.MainAxisAlignment.CENTER,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=20
            ),
            padding=25,
            bgcolor="#F1F8E9",
            border_radius=20,
            width=380,
            shadow=ft.BoxShadow(blur_radius=15, spread_radius=1, color=ft.Colors.with_opacity(0.2, ft.Colors.BLACK))
        )

        upload_count_text = ft.Text("Imagens carregadas: 0", size=16, color="#424242")
        upload_progress = ft.ProgressBar(width=340, color="#4CAF50", bgcolor="#E0E0E0", visible=False)
        upload_images_column = ft.Column()
        refresh_button = ft.IconButton(
            icon=ft.Icons.REFRESH,
            icon_size=24,
            tooltip="Atualizar",
            on_click=lambda e: update_upload_display(),
            icon_color="#4CAF50"
        )

        btn_upload = ft.ElevatedButton(
            "Carregar Imagens",
            on_click=lambda e: (page.launch_url(f"http://{SERVER_IP}:5050/upload.html"), poll_uploads()),
            width=280,
            bgcolor="#4CAF50",
            color=ft.Colors.WHITE,
            style=button_style,
            content=ft.Row(
                controls=[ft.Icon(ft.Icons.CAMERA_ALT_OUTLINED, size=20, color="white"),
                          ft.Text("Carregar Imagens", size=18)],
                alignment=ft.MainAxisAlignment.CENTER,
                spacing=10
            ),
            disabled=True  # Inicialmente desabilitado
        )

        container_upload = ft.Container(
            content=ft.Column(
                controls=[
                    ft.Row(controls=[upload_count_text, refresh_button], alignment=ft.MainAxisAlignment.CENTER),
                    upload_progress,
                    upload_images_column,
                    btn_upload
                ],
                alignment=ft.MainAxisAlignment.CENTER,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=20
            ),
            padding=25,
            bgcolor="#F1F8E9",
            border_radius=20,
            width=380,
            shadow=ft.BoxShadow(blur_radius=15, spread_radius=1, color=ft.Colors.with_opacity(0.2, ft.Colors.BLACK))
        )

        progress_ring = ft.ProgressRing(visible=False, width=60, height=60, color="#4CAF50")
        progress_text = ft.Text("", size=18, color="#2E7D32")
        results_container = ft.Column(
            alignment=ft.MainAxisAlignment.CENTER,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            spacing=20
        )

        def update_upload_display():
            os.makedirs(INPUT_FOLDER, exist_ok=True)
            files = [f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith((".jpg", ".png"))]
            num_imagens = len(files)

            # Atualizar o texto de contagem de imagens com informação sobre o número recomendado
            num_folhas_recomendadas = APP_STATE.get("num_folhas_recomendadas")
            if num_folhas_recomendadas is not None and isinstance(num_folhas_recomendadas, int) and num_folhas_recomendadas > 0:
                if num_imagens == num_folhas_recomendadas:
                    status_cor = "#4CAF50"
                elif num_imagens < num_folhas_recomendadas:
                    status_cor = "#FF9800"
                else:
                    status_cor = "#D32F2F"
                upload_count_text.value = f"Imagens: {num_imagens}/{num_folhas_recomendadas} recomendadas"
                upload_count_text.color = status_cor

                # Atualizar a barra de progresso
                upload_progress.visible = True
                num_folhas_recomendadas = APP_STATE.get("num_folhas_recomendadas")
                if isinstance(num_folhas_recomendadas, int) and num_folhas_recomendadas > 0:
                    num_folhas = num_folhas_recomendadas
                    upload_progress.value = min(1.0, num_imagens / num_folhas)
                else:
                    upload_progress.value = 0.0
                upload_progress.color = status_cor
            else:
                upload_count_text.value = f"n° de imagens carregadas: {num_imagens}"
                upload_count_text.color = "#424242"
                upload_progress.visible = False

            # Limpar controles existentes
            upload_images_column.controls.clear()

            # Adicionar cada imagem com ícone (sem miniatura)
            for f in files:
                upload_images_column.controls.append(
                    ft.Container(
                        content=ft.Row(
                            controls=[
                                ft.Icon(ft.Icons.IMAGE, size=24, color="#1976D2"),
                                ft.Text(f, size=14, color="#424242", width=220),
                                ft.IconButton(
                                    icon=ft.Icons.CLOSE,
                                    icon_size=18,
                                    icon_color="#D32F2F",
                                    tooltip="Remover imagem",
                                    on_click=lambda e, fn=f: (
                                        os.remove(os.path.join(INPUT_FOLDER, fn)),
                                        [os.remove(p) if os.path.exists(p) else None for p in [
                                            os.path.join(OUTPUT_FOLDER, fn),
                                            os.path.join(PLOTS_FOLDER, f"{os.path.splitext(fn)[0]}_inferencia.jpg")
                                        ]],
                                        update_upload_display()
                                    )
                                )
                            ],
                            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                            spacing=5,
                        ),
                        padding=ft.padding.only(left=5, right=5, top=5, bottom=5),
                        margin=ft.margin.only(bottom=5),
                        bgcolor="#F5F5F5",
                        border_radius=10,
                        width=320
                    )
                )

            # Configurar o container para melhor visualização
            if files:
                upload_images_column.height = min(200, len(files) * 55)
                upload_images_column.scroll = ft.ScrollMode.AUTO
                upload_images_column.width = 340
            else:
                upload_images_column.height = None
                upload_images_column.scroll = None

            btn_calcular_severidade.disabled = not files
            page.update()

        def poll_uploads():
            update_upload_display()
            # Reduzir a frequência de polling para diminuir o uso de recursos
            threading.Timer(3, poll_uploads).start()

        def calcular_severidade_callback(e):
            # Verificar se o número de imagens carregadas é diferente do número de folhas recomendadas
            os.makedirs(INPUT_FOLDER, exist_ok=True)
            files = [f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith((".jpg", ".png"))]
            num_imagens = len(files)

            def iniciar_processamento():
                threading.Thread(target=processing, daemon=True).start()

            def processing():
                progress_text.value, progress_ring.visible = "Pre-processando...", True
                page.update()
                pre_processamento()
                progress_text.value = "Realizando Inferência com modelo CNN..."
                page.update()
                sev_media = calcular_severidade()
                progress_text.value, progress_ring.visible = f"Severidade média: {sev_media:.2f}%", False
                results_container.controls.clear()

                weather_data = APP_STATE.get("weather_data") or {}
                values = weather_data.get("data", {}).get("values", {})
                temperature = float(values.get("temperature", "N/A")) if "temperature" in values else "N/A"
                humidity = float(values.get("humidity", "N/A")) if "humidity" in values else "N/A"
                precipitation_probability = float(
                    values.get("precipitationProbability", "N/A")) if "precipitationProbability" in values else "N/A"
                wind_speed_kmh = float(values.get("windSpeed", "N/A")) * 3.6 if "windSpeed" in values else "N/A"

                condicoes_ideais = True
                condicoes_mensagem = []
                if temperature != "N/A" and not (18 <= temperature <= 30):
                    condicoes_ideais = False
                    condicoes_mensagem.append(f"Temperatura: {temperature}°C (Fora do intervalo ideal de 18°C a 30°C)")
                if humidity != "N/A" and not (50 <= humidity <= 90):
                    condicoes_ideais = False
                    condicoes_mensagem.append(f"Umidade: {humidity}% (Fora do intervalo ideal de 50% a 90%)")
                if wind_speed_kmh != "N/A" and not (3 <= wind_speed_kmh <= 10):
                    condicoes_ideais = False
                    condicoes_mensagem.append(
                        f"Vento: {float(wind_speed_kmh):.1f} km/h (Fora do intervalo ideal de 3 km/h a 10 km/h)")
                if precipitation_probability != "N/A" and precipitation_probability > 50:
                    condicoes_ideais = False
                    condicoes_mensagem.append(
                        f"Probabilidade de Chuva: {precipitation_probability}% (Acima do limite ideal de 50%)")

                pulverizacao_mensagem = "Condições ideais para pulverização." if condicoes_ideais else (
                        "Não são condições ideais para pulverização.\n\n" + "\n".join(condicoes_mensagem) +
                        (
                            f"\n\nHorário ideal para pulverização: {next(((datetime.fromisoformat(h['time']).strftime('%d/%m/%Y às %H:%Mh')) for h in APP_STATE.get('clima_previsao', {}).get('timelines', {}).get('hourly', [])[:48] if (datetime.fromisoformat(h['time']) > datetime.now(timezone.utc) and all([18 <= h['values']['temperature'] <= 30, 50 <= h['values']['humidity'] <= 90, 3 <= h['values']['windSpeed'] * 3.6 <= 10, h['values']['precipitationProbability'] <= 50]))), 'Não há previsão de condições ideais nas próximas 48 horas.')}" if APP_STATE.get('clima_previsao') else "\nDados de previsão não disponíveis.")
                        )

                subbox_pulverizacao = ft.Container(
                    content=ft.Column(
                        controls=[
                            ft.Icon(ft.Icons.AIR, size=32, color="#1976D2"),
                            ft.Text("Condições de Pulverização", size=20, weight=ft.FontWeight.BOLD,
                                    text_align=ft.TextAlign.CENTER, color="#2E7D32"),
                            ft.Icon(ft.Icons.CHECK_CIRCLE, size=28, color="#4CAF50") if condicoes_ideais else ft.Icon(
                                ft.Icons.WARNING, size=28, color="#D32F2F"),
                            ft.Text(pulverizacao_mensagem, size=16, text_align=ft.TextAlign.CENTER, color="#424242")
                        ],
                        alignment=ft.MainAxisAlignment.CENTER,
                        horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                        spacing=10
                    ),
                    padding=25,
                    bgcolor="#F1F8E9",
                    border_radius=20,
                    width=380,
                    shadow=ft.BoxShadow(blur_radius=15, spread_radius=1,
                                        color=ft.Colors.with_opacity(0.2, ft.Colors.BLACK))
                )

                recomendacao_text = (
                    "Para severidades médias abaixo de 5% recomenda-se o uso de tratamentos alternativos, como a utilização de calda bordalesa.\n\n"
                    "Passo a passo para a elaboração da calda bordalesa:\n"
                    "1. Diluição do sulfato de cobre:\n   - Pegue 200 g de sulfato de cobre e coloque-o dentro de um pano, formando um saquinho.\n   - Amarre o saquinho na ponta de uma vara e mergulhe em aproximadamente 5 litros de água fria ou morna por 4 a 24 horas.\n"
                    "2. Preparo do leite de cal:\n   - Coloque 200 g de cal virgem em 2 litros de água e misture bem.\n"
                    "3. Mistura dos ingredientes:\n   - Derrame vagarosamente o sulfato de cobre diluído sobre o leite de cal.\n"
                    "4. Verificação da acidez:\n   - Mergulhe um objeto de ferro na calda por 3 minutos. Se escurecer, acrescente cal.\n"
                    "5. Filtragem e aplicação:\n   - Coe a calda e aplique com pulverizador.\n\n"
                    "Fonte: BRASIL. Ministério da Agricultura, Pecuária e Abastecimento. Calda bordalesa. Coordenação de Agroecologia, [s.d.]. Disponível em: <www.agricultura.gov.br/desenvolvimento-sustentavel/organicos>."
                ) if sev_media < 5 else (
                    "Uso de Fungicida:\nDevido à severidade média superior a 5%, recomenda-se o uso de fungicida.\n"
                    "Procure orientação técnica para escolha e aplicação adequada."
                )
                extra_controls = [
                    ft.Container(
                        content=ft.Row(
                            controls=[
                                ft.IconButton(
                                    icon=ft.Icons.PICTURE_AS_PDF,
                                    icon_color="#D32F2F",
                                    icon_size=28,
                                    tooltip="Baixar PDF da Calda Bordalesa",
                                    on_click=lambda _: page.launch_url(
                                        f"http://{SERVER_IP}:5050/assets/calda-bordalesa.pdf")
                                ),
                                ft.Text("Baixar instruções em PDF", size=14, color="#424242")
                            ],
                            alignment=ft.MainAxisAlignment.CENTER,
                            spacing=10
                        ),
                        padding=15
                    ),
                    ft.Container(
                        content=ft.Row(
                            controls=[
                                ft.IconButton(
                                    icon=ft.Icons.PLAY_CIRCLE_FILL_ROUNDED,
                                    icon_color="#D32F2F",
                                    icon_size=28,
                                    tooltip="Assistir vídeo tutorial",
                                    on_click=lambda _: page.launch_url("https://www.youtube.com/watch?v=If2wHR-XOIc")
                                ),
                                ft.Text("Assistir vídeo tutorial", size=14, color="#424242")
                            ],
                            alignment=ft.MainAxisAlignment.CENTER,
                            spacing=10
                        ),
                        padding=15
                    )
                ] if sev_media < 5 else []

                recomendacao_controls = [
                    ft.Container(
                        content=ft.Column(
                            controls=[
                                         ft.Row(
                                             controls=[
                                                 ft.Icon(ft.Icons.DESCRIPTION, size=20, color="#2E7D32"),
                                                 ft.Text("Recomendações", size=20, weight=ft.FontWeight.BOLD,
                                                         color="#2E7D32")
                                             ],
                                             alignment=ft.MainAxisAlignment.CENTER
                                         ),
                                         ft.Text(recomendacao_text, size=16, text_align=ft.TextAlign.JUSTIFY,
                                                 color="#424242")
                                     ] + extra_controls + ([subbox_pulverizacao] if sev_media < 5 else []),
                            spacing=15
                        ),
                        padding=25,
                        bgcolor="#FFF8E1",
                        border_radius=20,
                        width=380,
                        shadow=ft.BoxShadow(blur_radius=15, spread_radius=1,
                                            color=ft.Colors.with_opacity(0.2, ft.Colors.BLACK))
                    )
                ]

                results_container.controls = recomendacao_controls + [
                    ft.Container(
                        content=ft.Column(
                            controls=[
                                ft.Row(
                                    controls=[
                                        ft.Icon(ft.Icons.IMAGE, size=20, color="#2E7D32"),
                                        ft.Text("Plotagens da severidade", size=20, weight=ft.FontWeight.BOLD,
                                                color="#2E7D32")
                                    ],
                                    alignment=ft.MainAxisAlignment.CENTER
                                ),
                                ft.Column(
                                    controls=[
                                        ft.Column(
                                            controls=[
                                                ft.Image(
                                                    src=os.path.join("Plots_Inferencia", f),
                                                    width=320,
                                                    height=320,
                                                    fit=ft.ImageFit.CONTAIN,
                                                    border_radius=15
                                                ),
                                                ft.Text(f, size=14, color="#424242")
                                            ],
                                            alignment=ft.MainAxisAlignment.CENTER
                                        ) for f in os.listdir(PLOTS_FOLDER) if f.lower().endswith((".jpg", ".png"))
                                    ],
                                    scroll=ft.ScrollMode.AUTO
                                )
                            ],
                            spacing=15
                        ),
                        padding=25,
                        bgcolor="#F1F8E9",
                        border_radius=20,
                        width=380,
                        shadow=ft.BoxShadow(blur_radius=15, spread_radius=1,
                                            color=ft.Colors.with_opacity(0.2, ft.Colors.BLACK))
                    )
                ]
                page.update()

            # Iniciar o processamento diretamente, sem mostrar o diálogo de alerta
            iniciar_processamento()

        btn_calcular_severidade = ft.ElevatedButton(
            "Calcular Severidade com IA",
            disabled=True,
            on_click=calcular_severidade_callback,
            width=300,
            bgcolor="#1976D2",
            color=ft.Colors.WHITE,
            style=button_style,
            content=ft.Row(
                controls=[ft.Icon(ft.Icons.AUTO_FIX_HIGH_OUTLINED, size=20, color="white"),
                          ft.Text("Calcular Severidade com IA", size=18)],
                alignment=ft.MainAxisAlignment.CENTER,
                spacing=10
            )
        )

        page.add(ft.Column(
            controls=[
                header_avalia,
                container_amostragem,
                resultado_container,
                container_upload,
                ft.Container(content=btn_calcular_severidade, width=300, alignment=ft.alignment.center),
                progress_ring,
                progress_text,
                results_container,
                ft.ElevatedButton(
                    "Voltar",
                    on_click=lambda e: mostrar_nova_tela(),
                    bgcolor="#4CAF50",
                    color=ft.Colors.WHITE,
                    style=button_style
                )
            ],
            alignment=ft.MainAxisAlignment.CENTER,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            scroll=ft.ScrollMode.AUTO,
            expand=True
        ))
        poll_uploads()

    def abrir_tela_recomendacao(e):
        page.clean()
        risco = APP_STATE.get("risco_predominante", "N/A")
        # Corrigido: substituindo page.window_width e page.window_height por valores fixos ou variáveis apropriadas
        graph_image = ft.Image(
            src=generate_risk_graph(APP_STATE.get("classificacao_list", [])),
            width=600,  # Valor fixo ou defina conforme necessário
            height=350,  # Valor fixo ou defina conforme necessário
            fit=ft.ImageFit.CONTAIN,
            border_radius=15
        ) if APP_STATE.get("classificacao_list") else ft.Text("Dados de risco não disponíveis.", size=20,
                                                              color="#D32F2F")

        weather_data = APP_STATE.get("weather_data") or {}
        values = weather_data.get("data", {}).get("values", {})
        temperature = float(values.get("temperature", "N/A")) if "temperature" in values else "N/A"
        humidity = float(values.get("humidity", "N/A")) if "humidity" in values else "N/A"
        precipitation_probability = float(
            values.get("precipitationProbability", "N/A")) if "precipitationProbability" in values else "N/A"
        wind_speed_kmh = float(values.get("windSpeed", "N/A")) * 3.6 if "windSpeed" in values else "N/A"

        condicoes_ideais = True
        condicoes_mensagem = []
        if temperature != "N/A" and not (18 <= temperature <= 30):
            condicoes_ideais = False
            condicoes_mensagem.append(f"Temperatura: {temperature}°C (Fora do intervalo ideal de 18°C a 30°C)")
        if humidity != "N/A" and not (50 <= humidity <= 90):
            condicoes_ideais = False
            condicoes_mensagem.append(f"Umidade: {humidity}% (Fora do intervalo ideal de 50% a 90%)")
        if wind_speed_kmh != "N/A" and not (3 <= wind_speed_kmh <= 10):
            condicoes_ideais = False
            condicoes_mensagem.append(f"Vento: {float(wind_speed_kmh):.1f} km/h (Fora do intervalo ideal de 3 km/h a 10 km/h)")
        if precipitation_probability != "N/A" and precipitation_probability > 50:
            condicoes_ideais = False
            condicoes_mensagem.append(
                f"Probabilidade de Chuva: {precipitation_probability}% (Acima do limite ideal de 50%)")

        pulverizacao_mensagem = "Condições ideais para pulverização." if condicoes_ideais else (
                "Não são condições ideais para pulverização.\n\n" + "\n".join(condicoes_mensagem) +
                (
                    f"\n\nHorário ideal para pulverização: {next(((datetime.fromisoformat(h['time']).strftime('%d/%m/%Y às %H:%Mh')) for h in APP_STATE.get('clima_previsao', {}).get('timelines', {}).get('hourly', [])[:48] if (datetime.fromisoformat(h['time']) > datetime.now(timezone.utc) and all([18 <= h['values']['temperature'] <= 30, 50 <= h['values']['humidity'] <= 90, 3 <= h['values']['windSpeed'] * 3.6 <= 10, h['values']['precipitationProbability'] <= 50]))), 'Não há previsão de condições ideais nas próximas 48 horas.')}" if APP_STATE.get('clima_previsao') else "\nDados de previsão não disponíveis.")
                )

        subbox_pulverizacao = ft.Container(
            content=ft.Column(
                controls=[
                    ft.Icon(ft.Icons.AIR, size=32, color="#1976D2"),
                    ft.Text("Condições de Pulverização", size=20, weight=ft.FontWeight.BOLD,
                            text_align=ft.TextAlign.CENTER, color="#2E7D32"),
                    ft.Icon(ft.Icons.CHECK_CIRCLE, size=28, color="#4CAF50") if condicoes_ideais else ft.Icon(
                        ft.Icons.WARNING, size=28, color="#D32F2F"),
                    ft.Text(pulverizacao_mensagem, size=16, text_align=ft.TextAlign.CENTER, color="#424242")
                ],
                alignment=ft.MainAxisAlignment.CENTER,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=10
            ),
            padding=25,
            bgcolor="#F1F8E9",
            border_radius=20,
            width=380,
            shadow=ft.BoxShadow(blur_radius=15, spread_radius=1, color=ft.Colors.with_opacity(0.2, ft.Colors.BLACK))
        )

        page.add(
    ft.Column(
        controls=[
            ft.Container(
                content=graph_image,
                padding=20,
                bgcolor=ft.Colors.WHITE,
                border_radius=20,
                alignment=ft.alignment.center,
                width=380,
                shadow=ft.BoxShadow(
                    blur_radius=15,
                    spread_radius=1,
                    color=ft.Colors.with_opacity(0.2, ft.Colors.BLACK)
                )
            ),
            ft.Container(
                padding=20,
                bgcolor=ft.Colors.WHITE,
                border_radius=20,
                alignment=ft.alignment.center,
                width=380,
                shadow=ft.BoxShadow(
                    blur_radius=15,
                    spread_radius=1,
                    color=ft.Colors.with_opacity(0.2, ft.Colors.BLACK)
                ),
                content=ft.Column(
                    controls=[
                        ft.Container(
                            content=ft.Column(
                                controls=[
                                    ft.Text(
                                        "Recomendações para Risco Baixo/Moderado",
                                        size=20,
                                        weight=ft.FontWeight.BOLD,
                                        color="#2E7D32",
                                        text_align=ft.TextAlign.CENTER
                                    ),
                                    ft.Text(
                                        "Se não existirem sinais doença e o risco for baixo ou moderado, recomenda-se observação contínua, irrigação adequada e monitoramento regular.",
                                        size=16,
                                        text_align=ft.TextAlign.JUSTIFY,
                                        color="#424242"
                                    )
                                ],
                                spacing=15
                            ),
                            padding=25,
                            bgcolor="#FFF8E1",
                            border_radius=20,
                            width=380,
                            shadow=ft.BoxShadow(
                                blur_radius=15,
                                spread_radius=1,
                                color=ft.Colors.with_opacity(0.2, ft.Colors.BLACK)
                            )
                        ),
                        ft.Container(
                            content=ft.Column(
                                controls=[
                                    ft.Text(
                                        "Recomendações para Risco Elevado/Alto",
                                        size=20,
                                        weight=ft.FontWeight.BOLD,
                                        color="#2E7D32",
                                        text_align=ft.TextAlign.CENTER
                                    ),
                                    ft.Text(
                                        "Se não existirem sinais da doença e o risco for elevado ou alto, recomenda-se tratamento preventivo com calda bordalesa.",
                                        size=16,
                                        text_align=ft.TextAlign.JUSTIFY,
                                        color="#424242"
                                    ),
                                    ft.Row(
                                        controls=[
                                            ft.IconButton(
                                                icon=ft.Icons.PICTURE_AS_PDF,
                                                icon_color="#D32F2F",
                                                icon_size=28,
                                                tooltip="Baixar PDF da Calda Bordalesa",
                                                on_click=lambda _: page.launch_url(
                                                    f"http://{SERVER_IP}:5050/assets/calda-bordalesa.pdf")
                                            ),
                                            ft.Text(
                                                "Baixar instruções em PDF",
                                                size=14,
                                                color="#424242"
                                            )
                                        ],
                                        alignment=ft.MainAxisAlignment.CENTER,
                                        spacing=10
                                    ),
                                    ft.Row(
                                        controls=[
                                            ft.IconButton(
                                                icon=ft.Icons.PLAY_CIRCLE_FILL_ROUNDED,
                                                icon_color="#D32F2F",
                                                icon_size=28,
                                                tooltip="Assistir vídeo tutorial",
                                                on_click=lambda _: page.launch_url(
                                                    "https://www.youtube.com/watch?v=If2wHR-XOIc")
                                            ),
                                            ft.Text(
                                                "Assistir vídeo tutorial",
                                                size=14,
                                                color="#424242"
                                            )
                                        ],
                                        alignment=ft.MainAxisAlignment.CENTER,
                                        spacing=10
                                    ),
                                    ft.Text(
                                        "Passo a passo para a elaboração da calda bordalesa:\n"
                                        "1. Diluição do sulfato de cobre: 200 g em 5L de água por 4-24h.\n"
                                        "2. Preparo do leite de cal: 200 g de cal virgem em 2L de água.\n"
                                        "3. Mistura: Adicione sulfato ao leite de cal lentamente.\n"
                                        "4. Verificação: Teste com ferro; ajuste acidez com cal se necessário.\n"
                                        "5. Aplique após filtrar.\n\n"
                                        "Fonte: BRASIL. Ministério da Agricultura, Pecuária e Abastecimento. Calda bordalesa. Coordenação de Agroecologia, [s.d.]. "
                                        "Disponível em: <www.agricultura.gov.br/desenvolvimento-sustentavel/organicos>.",
                                        size=14,
                                        text_align=ft.TextAlign.JUSTIFY,
                                        color="#424242"
                                    ),
                                    subbox_pulverizacao
                                ],
                                spacing=15
                            ),
                            padding=25,
                            bgcolor="#FFF8E1",
                            border_radius=20,
                            width=380,
                            shadow=ft.BoxShadow(
                                blur_radius=15,
                                spread_radius=1,
                                color=ft.Colors.with_opacity(0.2, ft.Colors.BLACK)
                            )
                        )
                    ],
                    alignment=ft.MainAxisAlignment.CENTER,
                    spacing=20
                )
            ),
            ft.Row(
                controls=[
                    ft.ElevatedButton(
                        "Voltar",
                        on_click=lambda e: mostrar_nova_tela(),
                        bgcolor="#4CAF50",
                        color=ft.Colors.WHITE,
                        style=button_style
                    )
                ],
                alignment=ft.MainAxisAlignment.CENTER
            )
        ],
        alignment=ft.MainAxisAlignment.CENTER,
        horizontal_alignment=ft.CrossAxisAlignment.CENTER,
        scroll=ft.ScrollMode.AUTO,
        expand=True
    )
)

    def abrir_tela_grafico(e):
        page.clean()
        # Gera debug detalhado da classificação de risco para as próximas 48 horas
        write_risk_48h_debug()
        # Corrigido: Removido o uso de page.window_width e page.window_height, pois esses atributos não existem.
        graph_image = ft.Image(
            src=generate_risk_graph(APP_STATE.get("classificacao_list", []) if APP_STATE.get("classificacao_list") else [
                (
                    "Risco Baixo" if (t < 20 or u < 80) else
                    "Risco Moderado" if (20 <= t < 25 and 80 <= u < 90) else
                    "Risco Elevado" if ((20 <= t < 25 and u >= 90) or (t >= 25 and 80 <= u < 90)) else
                    "Risco Alto" if (t >= 25 and u >= 90) else "Risco Baixo"
                )
                for entry in select_next_hours(APP_STATE.get("clima_previsao", {}).get("timelines", {}).get("hourly", []), 48)
                for t, u in [(entry.get("values", {}).get("temperature"), entry.get("values", {}).get("humidity"))]
                if t is not None and u is not None
            ]),
            width=350,
            height=200,
            fit=ft.ImageFit.CONTAIN,
            border_radius=15
        ) if APP_STATE.get("classificacao_list") else ft.Text("Dados de risco não disponíveis.", size=20, color="#D32F2F")
        page.add(
            ft.Column(
                controls=[
                    ft.Container(
                        content=graph_image,
                padding=20,
                bgcolor=ft.Colors.WHITE,
                border_radius=20,
                alignment=ft.alignment.center,
                width=380,
                shadow=ft.BoxShadow(
                    blur_radius=15,
                    spread_radius=1,
                    color=ft.Colors.with_opacity(0.2, ft.Colors.BLACK)
                )
            ),
            ft.ElevatedButton(
                "Voltar",
                on_click=lambda e: mostrar_nova_tela(),
                bgcolor="#4CAF50",
                color=ft.Colors.WHITE,
                style=button_style
            )
        ],
        alignment=ft.MainAxisAlignment.CENTER,
        horizontal_alignment=ft.CrossAxisAlignment.CENTER,
        spacing=25,
        expand=True
    )
)


    def mostrar_tela_inicial():
        for attr in ["weather_data", "clima_previsao", "lat", "lon", "local_sunrise", "local_sunset",
                     "risco_predominante"]:
            if hasattr(page, attr):
                delattr(page, attr)
        page.clean()
        page.add(
            header,
            dropdown_cultura,
            dropdown_doenca,
            dropdown_cidade,
            ft.Column(
                controls=[button_ok, alerta_texto],
                alignment=ft.MainAxisAlignment.CENTER,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=20
            )
        )

    def mostrar_nova_tela(cidade_selecionada: str = "", cultura_selecionada: str = ""):
        page.clean()
        APP_STATE["cidade_selecionada"] = cidade_selecionada or APP_STATE.get("cidade_selecionada", "")
        APP_STATE["cultura_selecionada"] = cultura_selecionada or APP_STATE.get("cultura_selecionada", "")
        init_debug_log({
            "acao": "Comecar",
            "cidade_selecionada": APP_STATE["cidade_selecionada"],
            "cultura_selecionada": APP_STATE["cultura_selecionada"],
            "server_ip": SERVER_IP
        })
        # Assegura que os dados climáticos estejam disponíveis antes de usar weather_code
        lat = CITY_COORDINATES[APP_STATE["cidade_selecionada"]]["lat"]
        lon = CITY_COORDINATES[APP_STATE["cidade_selecionada"]]["lon"]
        APP_STATE["lat"], APP_STATE["lon"] = lat, lon

        APP_STATE["local_sunrise"], APP_STATE["local_sunset"] = get_sun_times(lat, lon)
        APP_STATE["weather_data"] = get_weather_data(lat, lon)
        APP_STATE["clima_previsao"] = get_weather_data_prev(lat, lon)
        print("[DEBUG] clima_previsao (forecast):", APP_STATE["clima_previsao"])

        weather_data = APP_STATE.get("weather_data") or {}
        print("[DEBUG] weather_data:", weather_data)  # Depuração
        values = weather_data.get("data", {}).get("values", {})
        weather_code = int(values.get("weatherCode", 0))
        print("[DEBUG] weather_code:", weather_code)  # Depuração

        sunrise = APP_STATE.get("local_sunrise")
        sunset = APP_STATE.get("local_sunset")
        agora = datetime.now().astimezone()
        if sunrise and sunset and sunrise <= agora <= sunset:
            periodo = "d"
        else:
            periodo = "n"
        icon_filename = f"{weather_code}_{periodo}.png"
        icon_path = os.path.join("Assets", "icones_weathercode_openmeteo", icon_filename)
        print("[DEBUG] icon_path:", icon_path, "exists:", os.path.exists(icon_path))  # Depuração
        if not os.path.exists(icon_path):
            icon_path = None  # Não exibe ícone se não existir

        novo_header = ft.Row(
            controls=[
                ft.Icon(ft.Icons.ECO_ROUNDED, color="#2E7D32", size=40),
                ft.Text("CultivaTrack", size=32, weight=ft.FontWeight.BOLD, color="#2E7D32")
            ],
            alignment=ft.MainAxisAlignment.CENTER,
            spacing=15
        )
        lat, lon = CITY_COORDINATES[APP_STATE["cidade_selecionada"]]["lat"], CITY_COORDINATES[APP_STATE["cidade_selecionada"]]["lon"]
        APP_STATE["lat"], APP_STATE["lon"] = lat, lon

        # Mova a atribuição de sunrise/sunset para fora do 'if'
        APP_STATE["local_sunrise"], APP_STATE["local_sunset"] = get_sun_times(lat, lon)  # <--- Mova esta linha para cá!
        if "weather_data" not in APP_STATE:
            APP_STATE["weather_data"] = get_weather_data(lat, lon)
            APP_STATE["clima_previsao"] = get_weather_data_prev(lat, lon)
        print("[DEBUG] clima_previsao (forecast):", APP_STATE["clima_previsao"])

        APP_STATE["weather_data"] = get_weather_data(lat, lon)
        print("[DEBUG] weather_data (realtime):", APP_STATE["weather_data"])

        historico = get_weather_history(APP_STATE["lat"], APP_STATE["lon"])

        weather_data = APP_STATE.get("weather_data") or {}
        values = weather_data.get("data", {}).get("values", {})
        temperature = float(values.get("temperature", "N/A")) if "temperature" in values else "N/A"
        humidity = float(values.get("humidity", "N/A")) if "humidity" in values else "N/A"
        precipitation_probability = float(
            values.get("precipitationProbability", "N/A")) if "precipitationProbability" in values else "N/A"
        weather_code = int(values.get("weatherCode", 0))
        wind_speed_kmh = float(values.get("windSpeed", "N/A")) * 3.6 if "windSpeed" in values and values.get("windSpeed", "N/A") != "N/A" else "N/A"
        append_debug_log(
            "ui.mapping_realtime",
            data={
                "origem_dados": "get_weather_data -> data.values",
                "mapeamento": {
                    "temperature(°C)": "values.temperature",
                    "humidity(%)": "values.humidity",
                    "precipitationProbability(%)": "values.precipitationProbability",
                    "windSpeed(km/h)": "values.windSpeed * 3.6",
                    "weatherCode": "values.weatherCode"
                },
                "valores_exibidos": {
                    "temperature": temperature,
                    "humidity": humidity,
                    "precipitationProbability": precipitation_probability,
                    "windSpeed_kmh": wind_speed_kmh,
                    "weatherCode": weather_code
                }
            },
            note="Resumo de como os campos alimentam a UI principal"
        )

        sunrise = APP_STATE.get("local_sunrise")
        sunset = APP_STATE.get("local_sunset")
        agora = datetime.now().astimezone()
        if sunrise and sunset and sunrise <= agora <= sunset:
            periodo = "d"
        else:
            periodo = "n"
        icon_filename = f"{weather_code}_{periodo}.png"
        icon_path = os.path.join("Assets", "icones_weathercode_openmeteo", icon_filename)
        print("[DEBUG] icon_path:", icon_path, "exists:", os.path.exists(icon_path))  # Depuração
        if not os.path.exists(icon_path):
            icon_path = None  # Não exibe ícone se não existir

        # Obtém a data do dia anterior
        data_anterior = (datetime.now().astimezone() - timedelta(days=1)).strftime("%d/%m/%Y")
        # Obtém o horário e valor da ET₀ no instante mais recente disponível
        if historico and historico.get("timelines", {}).get("current"):
            ultimo_horario = historico["timelines"]["current"].get("time")
            intervalo_horario = datetime.fromisoformat(ultimo_horario).strftime("%H:%M") if ultimo_horario else "N/A"
            evap_atual_val = historico["timelines"]["current"].get("value")
        elif historico and historico.get("timelines", {}).get("hourly"):
            ultimo_horario = historico["timelines"]["hourly"][-1]["time"]
            intervalo_horario = datetime.fromisoformat(ultimo_horario).strftime("%H:%M")
            evap_atual_val = historico["timelines"]["hourly"][-1]['values'].get('evapotranspiration')
        else:
            intervalo_horario = "N/A"
            evap_atual_val = None

        evap_total = historico['timelines']['daily'][0]['values']['evapotranspirationSum'] if historico and "timelines" in historico and "daily" in historico["timelines"] and historico["timelines"]["daily"] else 'N/A'
        evap_atual = float(evap_atual_val) if isinstance(evap_atual_val, (int, float)) or (isinstance(evap_atual_val, str) and evap_atual_val.replace('.','',1).isdigit()) else 'N/A'
        append_debug_log(
            "ui.mapping_evapotranspiracao",
            data={
                "origem_dados": "get_weather_history -> timelines",
                "mapeamento": {
                    "evapotranspiracao_total_mm_dia": "timelines.daily[0].values.evapotranspirationSum",
                    "evapotranspiracao_atual_mm": "timelines.current.value (fallback: hourly[-1].values.evapotranspiration)",
                    "horario_atual": "timelines.current.time (ou hourly[-1].time)"
                },
                "valores_exibidos": {
                    "evap_total": evap_total,
                    "evap_atual": evap_atual,
                    "intervalo_horario": intervalo_horario
                }
            }
        )

        evap_text = (
            f"Evapotranspiração total em {data_anterior}:\n{(f'{evap_total:.3f}' if isinstance(evap_total, (int, float)) else evap_total)} mm/dia\n\n"
            f"Evapotranspiração atual ({intervalo_horario}):\n{(f'{evap_atual:.3f}' if isinstance(evap_atual, (int, float)) else evap_atual)} mm"
        )

        subbox_clima = ft.Container(
            content=ft.Column(
                controls=[
                    ft.Text("Clima Atual", size=22, weight=ft.FontWeight.BOLD, color="#2E7D32"),
                    ft.Row(
                        controls=[
                            ft.Icon(ft.Icons.PIN_DROP_ROUNDED, size=20, color="#4CAF50"),
                            ft.Text(APP_STATE["cidade_selecionada"], size=16, color="#424242")
                        ],
                        alignment=ft.MainAxisAlignment.START,
                        spacing=10
                    ),
                    ft.Row(
                        controls=[
                            ft.Icon(ft.Icons.LOCAL_FLORIST_ROUNDED, size=20, color="#4CAF50"),
                            ft.Text(APP_STATE["cultura_selecionada"], size=16, color="#424242")
                        ],
                        alignment=ft.MainAxisAlignment.START,
                        spacing=10
                    ),
                    ft.Image(src=f"icones_weathercode_openmeteo/{icon_filename}", width=100, height=100, fit=ft.ImageFit.CONTAIN) if icon_path else ft.Text("Ícone de clima não disponível", size=14, color="#D32F2F"),
                    ft.Text(WEATHER_CODES.get(weather_code, "Condição Desconhecida"), size=16,
                            text_align=ft.TextAlign.CENTER, color="#424242"),
                    ft.Text(
                        f"Temperatura: {('N/A' if temperature == 'N/A' else f'{float(temperature):.1f}')}°C\n"
                        f"Umidade: {('N/A' if humidity == 'N/A' else f'{float(humidity):.1f}')}%\n"
                        f"Probabilidade de Chuva: {('N/A' if precipitation_probability == 'N/A' else f'{float(precipitation_probability):.1f}')}%\n"
                        f"Velocidade do Vento: {('N/A' if wind_speed_kmh == 'N/A' else f'{float(wind_speed_kmh):.1f}')} km/h",
                        size=16,
                        text_align=ft.TextAlign.CENTER,
                        color="#424242"
                    )
                ],
                alignment=ft.MainAxisAlignment.CENTER,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=15
            ),
            padding=25,
            bgcolor=ft.Colors.WHITE,
            border_radius=20,
            width=380,
            shadow=ft.BoxShadow(blur_radius=15, spread_radius=1, color=ft.Colors.with_opacity(0.2, ft.Colors.BLACK))
        )
        if not weather_data or not values:
            page.add(ft.Text("Erro ao obter dados de clima. Verifique sua conexão, chave da API ou tente novamente mais tarde.", size=16, color="#D32F2F"))

        subbox_evapotranspiracao = ft.Container(
            content=ft.Column(
                controls=[
                    ft.Icon(ft.Icons.WATER_DROP, size=32, color="#1976D2"),
                    ft.Text("Evapotranspiração de Referência", size=20, weight=ft.FontWeight.BOLD,
                            text_align=ft.TextAlign.CENTER, color="#2E7D32"),
                    ft.Text(evap_text, size=16, text_align=ft.TextAlign.CENTER, color="#424242")
                ],
                alignment=ft.MainAxisAlignment.CENTER,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=10
            ),
            padding=25,
            bgcolor="#F1F8E9",
            border_radius=20,
            width=380,
            shadow=ft.BoxShadow(blur_radius=15, spread_radius=1, color=ft.Colors.with_opacity(0.2, ft.Colors.BLACK))
        )

        if APP_STATE.get("clima_previsao"):
            hourly_full = APP_STATE.get("clima_previsao", {}).get("timelines", {}).get("hourly", [])
            hourly_sel = select_next_hours(hourly_full, 48)
            classificacao_list = [
                (
                    "Risco Baixo" if (t < 20 or u < 80) else
                    "Risco Moderado" if (20 <= t < 25 and 80 <= u < 90) else
                    "Risco Elevado" if ((20 <= t < 25 and u >= 90) or (t >= 25 and 80 <= u < 90)) else
                    "Risco Alto" if (t >= 25 and u >= 90) else "Risco Baixo"
                )
                for entry in hourly_sel
                for t, u in [(entry.get("values", {}).get("temperature"), entry.get("values", {}).get("humidity"))]
                if t is not None and u is not None
            ]
            APP_STATE["classificacao_list"] = classificacao_list
            risco_counts = {r: classificacao_list.count(r) for r in
                            ["Risco Baixo", "Risco Moderado", "Risco Elevado", "Risco Alto"]}
            total_horas = len(classificacao_list) or 1
            alert_text = "Status de alerta climático para Cercosporiose (próximas 48h):\n\n" + \
                "\n".join(f"{k}: {v / total_horas * 100:.1f}%" for k, v in risco_counts.items())
            subbox_alerta = ft.Container(
                content=ft.Column(
                    controls=[
                        ft.Text(
                            "Status de alerta climático para Cercosporiose (próximas 48h)",
                            size=20,
                            weight=ft.FontWeight.BOLD,
                            text_align=ft.TextAlign.CENTER,
                            color="#2E7D32"
                        ),
                        ft.Text(alert_text, size=16, text_align=ft.TextAlign.CENTER, color="#424242"),
                        ft.ElevatedButton(
                            "Gráfico",
                            icon=ft.Icons.SHOW_CHART,
                            on_click=abrir_tela_grafico,
                            bgcolor="#1976D2",
                            color=ft.Colors.WHITE,
                            style=button_style
                        )
                    ],
                    alignment=ft.MainAxisAlignment.CENTER,
                    horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                    spacing=15
                ),
                padding=25,
                bgcolor="#F1F8E9",
                border_radius=20,
                width=380,
                shadow=ft.BoxShadow(blur_radius=15, spread_radius=1, color=ft.Colors.with_opacity(0.2, ft.Colors.BLACK))
            )
        else:
            subbox_alerta = ft.Container(
                content=ft.Text("Não foi possível obter dados climáticos.", size=16, color="#D32F2F"),
                padding=25,
                bgcolor="#F1F8E9",
                border_radius=20,
                width=380,
                shadow=ft.BoxShadow(blur_radius=15, spread_radius=1, color=ft.Colors.with_opacity(0.2, ft.Colors.BLACK))
            )
            APP_STATE["risco_predominante"] = "N/A"

        botao_avaliar = ft.Container(
            content=ft.ElevatedButton(
                "Avaliar Severidade",
                on_click=mostrar_tela_avaliar_severidade,
                disabled=True,
                width=280,
                bgcolor="#1976D2",
                color=ft.Colors.WHITE,
                style=button_style,
                content=ft.Row(
                    controls=[ft.Icon(ft.Icons.SEARCH, size=20, color="white"), ft.Text("Avaliar Severidade", size=18)],
                    alignment=ft.MainAxisAlignment.CENTER,
                    spacing=10
                )
            ),
            opacity=0.5
        )
        botao_recomendacao = ft.Container(
            content=ft.ElevatedButton(
                "Gerar Recomendação",
                on_click=abrir_tela_recomendacao,
                disabled=False,
                width=280,
                bgcolor="#FF9800",
                color=ft.Colors.WHITE,
                style=button_style,
                content=ft.Row(
                    controls=[ft.Icon(ft.Icons.ASSIGNMENT, size=20, color="white"),
                              ft.Text("Gerar Recomendação", size=18)],
                    alignment=ft.MainAxisAlignment.CENTER,
                    spacing=10
                )
            ),
            opacity=1.0
        )

        def toggle_botoes(e):
            value = e.control.value
            # Corrigindo: acessar o botão ElevatedButton dentro do Container
            if isinstance(botao_avaliar.content, ft.ElevatedButton):
                botao_avaliar.content.disabled = not value
            botao_avaliar.opacity = 1.0 if value else 0.5
            if isinstance(botao_recomendacao.content, ft.ElevatedButton):
                botao_recomendacao.content.disabled = value
            botao_recomendacao.opacity = 0.5 if value else 1.0
            page.update()

        botao_deslizante = ft.Container(
            content=ft.Column(
                controls=[
                    ft.Text("Existem sinais de cercosporiose no cultivo?", size=18, weight=ft.FontWeight.BOLD,
                            text_align=ft.TextAlign.CENTER, color="#2E7D32"),
                    ft.Row(
                        controls=[
                            ft.Text("Não", size=16, color="#4CAF50"),
                            ft.Switch(value=False, on_change=toggle_botoes, active_color="#4CAF50",
                                      thumb_color="#FFFFFF"),
                            ft.Text("Sim", size=16, color="#4CAF50")
                        ],
                        alignment=ft.MainAxisAlignment.CENTER,
                        spacing=20
                    )
                ],
                spacing=15
            ),
            padding=25,
            bgcolor=ft.Colors.WHITE,
            border_radius=20,
            width=380,
            shadow=ft.BoxShadow(blur_radius=15, spread_radius=1, color=ft.Colors.with_opacity(0.2, ft.Colors.BLACK))
        )

        botao_sobre = ft.ElevatedButton(
            "Sobre a Cercosporiose",
            on_click=lambda e: page.update(page.clean() or page.add(
                ft.Column(
                    controls=[
                        ft.Image(
                            src="chilli-cercospora-leaf-spot-pepper-1560239911.jpg",
                            width=320,
                            height=200,
                            fit=ft.ImageFit.CONTAIN,
                            border_radius=15
                        ),
                        ft.Container(
                            content=ft.Column(
                                controls=[
                                    ft.Text("Sintomas", size=22, weight=ft.FontWeight.BOLD, color="#2E7D32"),
                                    ft.Text(
                                        "Manchas circulares ou irregulares nas folhas.\nLesões com bordas escuras e centros claros.\nAmarelecimento e queda prematura das folhas.\nRedução da fotossíntese e da produtividade.\n\nÉ uma doença favorecida por temperatura acima de 25 °C e umidade do ar acima de 90%. Plantas com estresse nutricional são mais sensíveis.",
                                        size=16,
                                        text_align=ft.TextAlign.JUSTIFY,
                                        color="#424242"
                                    ),
                                    ft.Text("Controle", size=22, weight=ft.FontWeight.BOLD, color="#2E7D32"),
                                    ft.Text(
                                        "- Plantar sementes de boa qualidade;\n- Evitar plantio próximo a culturas velhas;\n- Pulverizar preventivamente com fungicidas;\n- Adubar corretamente;\n- Manejo adequado da irrigação;\n- Evitar épocas de chuva intensa;\n- Eliminar restos de cultura;\n- Rotação de culturas por pelo menos um ano;",
                                        size=16,
                                        text_align=ft.TextAlign.JUSTIFY,
                                        color="#424242"
                                    ),
                                    ft.Text(
                                        "Fonte:",
                                        size=16,
                                        weight=ft.FontWeight.BOLD,
                                        color="#2E7D32"
                                    ),
                                    ft.Text(
                                        "HENZ, Gilmar Paulo; LOPES, Carlos Alberto; REIS, Ailton. Mancha-de-cercóspora. Embrapa - Secretaria de Inteligência e Relações Estratégicas; Embrapa Hortaliças, 2022. Disponível em: https://www.embrapa.br/agencia-de-informacao-tecnologica/cultivos/pimenta/producao/doencas-e-pragas/doencas/fungicas/mancha-de-cercospora.",
                                        size=14,
                                        text_align=ft.TextAlign.JUSTIFY,
                                        color="#424242"
                                    )
                                ],
                                alignment=ft.MainAxisAlignment.START,
                                horizontal_alignment=ft.CrossAxisAlignment.START,
                                spacing=20
                            ),
                            padding=25,
                            bgcolor="#F1F8E9",
                            border_radius=20,
                            width=380,
                            shadow=ft.BoxShadow(blur_radius=15, spread_radius=1,
                                                color=ft.Colors.with_opacity(0.2, ft.Colors.BLACK))
                        ),
                        ft.ElevatedButton(
                            "Voltar",
                            on_click=lambda e: mostrar_nova_tela(),
                            bgcolor="#4CAF50",
                            color=ft.Colors.WHITE,
                            style=button_style
                        )
                    ],
                    alignment=ft.MainAxisAlignment.CENTER,
                    horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                    spacing=25,
                    scroll=ft.ScrollMode.AUTO,
                    expand=True
                )
            )),
            width=280,
            bgcolor="#4CAF50",
            color=ft.Colors.WHITE,
            style=button_style,
            content=ft.Row(
                controls=[ft.Icon(ft.Icons.INFO_OUTLINED, size=20, color="white"),
                          ft.Text("Sobre a Cercosporiose", size=18)],
                alignment=ft.MainAxisAlignment.CENTER,
                spacing=10
            )
        )

        botao_voltar = ft.ElevatedButton(
            "Voltar",
            on_click=lambda e: (page.clean(), mostrar_tela_inicial(), page.update()),
            bgcolor="#4CAF50",
            color=ft.Colors.WHITE,
            style=button_style
        )

        page.add(ft.Column(
            controls=[
                novo_header,
                subbox_clima,
                subbox_evapotranspiracao,
                subbox_alerta,
                botao_sobre,
                botao_deslizante,
                botao_avaliar,
                botao_recomendacao,
                ft.Row(controls=[botao_voltar], alignment=ft.MainAxisAlignment.CENTER)
            ],
            alignment=ft.MainAxisAlignment.CENTER,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            scroll=ft.ScrollMode.AUTO,
            expand=True,
            spacing=25
        ))

    def check_button_enable(e=None):
        button_ok.disabled = not all([dropdown_cultura.value, dropdown_doenca.value, dropdown_cidade.value])
        page.update()

    for dropdown in [dropdown_cultura, dropdown_doenca, dropdown_cidade]:
        dropdown.on_change = check_button_enable

    # Corrigido: SessionStorage não suporta atribuição direta via __setitem__.
    # Se precisar armazenar largura e altura, utilize variáveis globais ou outro método.
    # Exemplo de armazenamento em variáveis globais:
    global window_width, window_height
    window_width, window_height = 450, 700

    mostrar_tela_inicial()

# Fora da função main!
if __name__ == "__main__":
    ft.app(target=main, port=8080, view=ft.AppView.WEB_BROWSER)