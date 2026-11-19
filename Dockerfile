# Analysis container for Paper 4 (CPU only, no network needed at run time).
# Contains code only: no dataset, label file, prediction or model weight is ever copied in.
# Build:  docker build -t p4-analysis .
# Test:   docker run --rm --network none p4-analysis
# Run:    docker run --rm --network none -v "<data folder>:/data" p4-analysis \
#           python scripts/make_supplement.py --data /data --out /data/analysis/supplement
FROM python:3.10.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 MPLBACKEND=Agg \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN useradd --create-home --uid 10001 p4
WORKDIR /app
COPY requirements-analysis.txt .
RUN pip install --no-cache-dir -r requirements-analysis.txt
COPY --chown=p4:p4 . .
USER p4
# Default: the unit tests that need no study data
CMD ["python", "-m", "pytest", "-q", "-m", "not slow"]
