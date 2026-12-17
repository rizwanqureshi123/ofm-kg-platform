FROM python:3.12-slim

WORKDIR /app/ofm_kg
RUN pip install --no-cache-dir pandas pyarrow networkx numpy

COPY kg_artifacts /app/ofm_kg/kg_artifacts
COPY reasoning /app/ofm_kg/reasoning
COPY fusion/fusion_verification_metrics.json /app/ofm_kg/fusion/fusion_verification_metrics.json
COPY app /app/ofm_kg/app

EXPOSE 7860
ENV PORT=7860
ENV OFM_HOST=0.0.0.0

CMD ["python3", "app/server.py"]
