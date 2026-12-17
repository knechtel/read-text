"""Reconhece texto escrito à mão em uma imagem (ou foto da webcam) com TrOCR.

Uso:
    .venv/bin/python manuscrito.py                      # usa capturas/download.png
    .venv/bin/python manuscrito.py caminho/imagem.jpg
    .venv/bin/python manuscrito.py --camera             # tira foto com a webcam
    .venv/bin/python manuscrito.py imagem.png --mostrar # mostra as linhas detectadas

Na primeira execução o modelo (~1,3 GB) é baixado do Hugging Face; depois
fica em cache e o programa funciona off-line.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from transformers.utils import logging as hf_logging

# Esconde avisos e barras de progresso do carregamento do modelo.
hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()


PASTA_PROJETO = Path(__file__).resolve().parent
PASTA_CAPTURAS = PASTA_PROJETO / "capturas"
IMAGEM_PADRAO = PASTA_CAPTURAS / "download.png"
ARQUIVO_TEXTO = PASTA_CAPTURAS / "texto_manuscrito.txt"
MODELO = "microsoft/trocr-base-handwritten"
CAMERA = 0
TEMPO_ESPERA = 10


def capturar_foto():
    """Abre a webcam e tira a foto após a contagem regressiva."""
    PASTA_CAPTURAS.mkdir(parents=True, exist_ok=True)
    camera = cv2.VideoCapture(CAMERA)
    if not camera.isOpened():
        raise RuntimeError("Não foi possível abrir a webcam.")

    inicio = time.monotonic()
    try:
        while True:
            sucesso, frame = camera.read()
            if not sucesso:
                raise RuntimeError("Não foi possível capturar imagem da webcam.")
            restante = max(0, TEMPO_ESPERA - int(time.monotonic() - inicio))
            if restante == 0:
                foto = frame.copy()
                break
            cv2.putText(frame, f"Foto em {restante}s (Q cancela)", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow("Escrita a mao", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                return None
    finally:
        camera.release()
        cv2.destroyAllWindows()

    destino = PASTA_CAPTURAS / "manuscrito.jpg"
    cv2.imwrite(str(destino), foto)
    print(f"Foto salva em: {destino}")
    return foto


def segmentar_linhas(imagem, min_altura=12, folga=8):
    """Separa a imagem em faixas horizontais, uma por linha de texto.

    Usa a projeção horizontal da imagem binarizada: linhas de texto têm
    muitos pixels escuros, os espaços entre elas quase nenhum.
    """
    cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    binaria = cv2.adaptiveThreshold(
        cv2.GaussianBlur(cinza, (5, 5), 0), 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15,
    )
    # Junta os traços de cada linha horizontalmente para não quebrar palavras.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, kernel)

    projecao = binaria.sum(axis=1) / 255
    limiar = max(2, 0.02 * binaria.shape[1])
    tem_texto = projecao > limiar

    altura, largura = cinza.shape
    linhas = []
    inicio = None
    for y, ativo in enumerate(np.append(tem_texto, False)):
        if ativo and inicio is None:
            inicio = y
        elif not ativo and inicio is not None:
            if y - inicio >= min_altura:
                topo, base = max(0, inicio - folga), min(altura, y + folga)
                # Recorta também na horizontal, só onde há texto.
                colunas = np.where(binaria[inicio:y].sum(axis=0) > 0)[0]
                esq = max(0, colunas[0] - folga) if len(colunas) else 0
                dir_ = min(largura, colunas[-1] + folga) if len(colunas) else largura
                linhas.append((esq, topo, dir_, base))
            inicio = None

    # Se nada foi detectado, trata a imagem inteira como uma linha só.
    return linhas or [(0, 0, largura, altura)]


class LeitorManuscrito:
    def __init__(self, modelo=MODELO):
        print(f"Carregando modelo {modelo}...")
        self.processor = TrOCRProcessor.from_pretrained(modelo)
        self.model = VisionEncoderDecoderModel.from_pretrained(modelo)
        self.model.eval()

    @torch.inference_mode()
    def ler_linhas(self, recortes):
        imagens = [Image.fromarray(cv2.cvtColor(r, cv2.COLOR_BGR2RGB)) for r in recortes]
        pixels = self.processor(images=imagens, return_tensors="pt").pixel_values
        ids = self.model.generate(pixels, max_new_tokens=64, num_beams=4)
        return [t.strip() for t in self.processor.batch_decode(ids, skip_special_tokens=True)]


def mostrar_linhas(imagem, caixas):
    copia = imagem.copy()
    for esq, topo, dir_, base in caixas:
        cv2.rectangle(copia, (esq, topo), (dir_, base), (0, 200, 0), 2)
    cv2.imshow("Linhas detectadas (tecla fecha)", copia)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Reconhece escrita à mão.")
    parser.add_argument("imagem", nargs="?", default=str(IMAGEM_PADRAO))
    parser.add_argument("--camera", action="store_true", help="tira foto com a webcam")
    parser.add_argument("--mostrar", action="store_true", help="mostra as linhas detectadas")
    parser.add_argument("--linha-unica", action="store_true",
                        help="não segmenta: trata a imagem toda como uma linha")
    args = parser.parse_args()

    if args.camera:
        print("Posicione o papel diante da câmera, com boa iluminação.")
        imagem = capturar_foto()
        if imagem is None:
            print("Captura cancelada.")
            return
    else:
        imagem = cv2.imread(args.imagem)
        if imagem is None:
            raise SystemExit(f"Não foi possível abrir a imagem: {args.imagem}")

    altura, largura = imagem.shape[:2]
    caixas = [(0, 0, largura, altura)] if args.linha_unica else segmentar_linhas(imagem)
    print(f"{len(caixas)} linha(s) detectada(s).")
    if args.mostrar:
        mostrar_linhas(imagem, caixas)

    recortes = [imagem[topo:base, esq:dir_] for esq, topo, dir_, base in caixas]
    texto = "\n".join(LeitorManuscrito().ler_linhas(recortes))

    PASTA_CAPTURAS.mkdir(parents=True, exist_ok=True)
    ARQUIVO_TEXTO.write_text(texto + "\n", encoding="utf-8")
    print("\nTexto reconhecido:\n")
    print(texto)
    print(f"\nTexto salvo em: {ARQUIVO_TEXTO}")


if __name__ == "__main__":
    main()
