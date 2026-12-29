FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py params.yaml metrics.json ./
COPY scanopera scanopera
COPY models models
COPY data/processed data/processed
COPY reports reports
RUN useradd -m app && chown -R app /app
USER app
ENV GRADIO_SERVER_NAME=0.0.0.0 PORT=7860
EXPOSE 7860
CMD ["python", "app.py"]
