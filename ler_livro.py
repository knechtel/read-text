"""Fotografa uma página com a webcam e extrai o texto impresso com OCR."""

import time
from pathlib import Path

import cv2
import pytesseract


PASTA_PROJETO = Path(__file__).resolve().parent
PASTA_CAPTURAS = PASTA_PROJETO / "capturas"
ARQUIVO_IMAGEM = PASTA_CAPTURAS / "pagina_livro.jpg"
ARQUIVO_TEXTO = PASTA_CAPTURAS / "texto_livro.txt"
CAMERA = 0
TEMPO_ESPERA = 10


def capturar_foto():
    """Abre a webcam e captura a página após a contagem regressiva."""
    PASTA_CAPTURAS.mkdir(parents=True, exist_ok=True)
    camera = cv2.VideoCapture(CAMERA)
    if not camera.isOpened():
        raise RuntimeError("Não foi possível abrir a webcam.")

    inicio = time.monotonic()
    foto = None
    try:
        while True:
            sucesso, frame = camera.read()
            if not sucesso:
                raise RuntimeError("Não foi possível capturar imagem da webcam.")

            restante = max(0, TEMPO_ESPERA - int(time.monotonic() - inicio))
            if restante == 0:
                foto = frame.copy()
                break

            cv2.putText(
                frame,
                f"Enquadre a pagina: foto em {restante}s (Q cancela)",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("Captura da pagina", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                return None
    finally:
        camera.release()
        cv2.destroyAllWindows()

    if not cv2.imwrite(str(ARQUIVO_IMAGEM), foto):
        raise RuntimeError(f"Não foi possível salvar a foto em {ARQUIVO_IMAGEM}.")
    print(f"Foto salva em: {ARQUIVO_IMAGEM}")
    return foto


def preparar_imagem(imagem):
    """Amplia e melhora contraste para facilitar o OCR de texto impresso."""
    cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    altura, largura = cinza.shape
    ampliada = cv2.resize(
        cinza,
        (largura * 2, altura * 2),
        interpolation=cv2.INTER_CUBIC,
    )
    contraste = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(ampliada)
    suavizada = cv2.GaussianBlur(contraste, (3, 3), 0)
    _, binaria = cv2.threshold(
        suavizada, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return binaria


def ler_texto(imagem):
    """Extrai texto em português, preservando as linhas reconhecidas."""
    preparada = preparar_imagem(imagem)
    # PSM 6 considera a página como um bloco uniforme de texto.
    return pytesseract.image_to_string(preparada, lang="por", config="--oem 3 --psm 6")


def main():
    print("Posicione a página do livro diante da câmera, com boa iluminação.")
    print(f"A foto será tirada em {TEMPO_ESPERA} segundos.")
    imagem = capturar_foto()
    if imagem is None:
        print("Captura cancelada.")
        return

    texto = ler_texto(imagem)
    ARQUIVO_TEXTO.write_text(texto, encoding="utf-8")
    print("\nTexto reconhecido:\n")
    print(texto)
    print(f"\nTexto salvo em: {ARQUIVO_TEXTO}")


if __name__ == "__main__":
    main()
