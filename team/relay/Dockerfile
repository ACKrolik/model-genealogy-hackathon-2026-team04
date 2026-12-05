FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1
WORKDIR /app
COPY server.py doc.py board.html mgh install.sh ./
RUN useradd -r -u 10001 relay
USER relay
CMD ["python", "server.py"]
