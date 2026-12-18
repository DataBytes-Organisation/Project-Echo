ARG BASE_IMAGE=python:3.9-alpine 
FROM ${BASE_IMAGE} AS echo_api_builder

WORKDIR /build

# Install build dependencies for Alpine
RUN apk add --no-cache \
	gcc \
	g++ \
	musl-dev \
	linux-headers \
	libffi-dev \
	openssl-dev \
	python3-dev \
	make 

# Create virtual environment
RUN python -m venv /opt/venv 
ENV PATH="/opt/venv/bin:$PATH"

# Copy and install requirements
COPY requirements.txt requirements-test.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Test-only dependencies (mongomock, httpx) so `pytest` runs inside the
# container. Set INSTALL_TEST_DEPS=false to build a lean production image.
ARG INSTALL_TEST_DEPS=true
RUN if [ "$INSTALL_TEST_DEPS" = "true" ]; then \
		pip install --no-cache-dir -r requirements-test.txt; \
	fi


# Runtime stage - slim final image
FROM ${BASE_IMAGE}

WORKDIR /app

# Install only runtime dependencies (not build tools)
RUN apk add --no-cache \
	libstdc++ \
	libgcc

COPY --from=echo_api_builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY . /app

EXPOSE 9000

# Start the API using uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "9000"]
