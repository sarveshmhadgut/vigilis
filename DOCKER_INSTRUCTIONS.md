# Deploying Vigilis using Docker Hub

Follow these steps to package the application as a Docker container, push it to Docker Hub, and run it on a new server.

## Prerequisites

- **Docker** and **Docker Compose** installed on both the build machine and the target machine.
- A **Docker Hub** account (sign up at [hub.docker.com](https://hub.docker.com/)).
- Your `.env` file with `GOOGLE_API_KEY` (do not commit this to Git).

## 1. Local Machine: Build and Push

On your local machine (where the code resides):

### Login to Docker Hub

```bash
docker login
```

*Enter your Docker Hub username and password/token when prompted.*

### Build and Tag the Image

Identify your Docker Hub username. Replace `myusername` below with your actual username.

```bash
# Build the image and tag it directly for Docker Hub
docker build -t myusername/vigilis-app:latest .
```

### Push the Image

Upload your image to Docker Hub so it can be accessed from any machine.

```bash
docker push myusername/vigilis-app:latest
```

---

## 2. Remote Machine: Pull and Run

On the destination server:

### Pull the Image

Download the image you just pushed. No need to build anything here.

```bash
docker pull myusername/vigilis-app:latest
```

### Run the Container

Start the application. **You must provide your Google API key** as an environment variable.

**Option A: Test Run (Interactive)**
Use this to see logs immediately and verify it's working. Make sure your `.env` file is present in the current directory.

```bash
docker run -p 8000:8000 \
  --env-file .env \
  myusername/vigilis-app:latest
```

**Option B: Production Run (Detached)**
Use this to run the app in the background. It will restart automatically if the server reboots.

```bash
docker run -d \
  --name vigilis-app \
  --restart always \
  -p 8000:8000 \
  --env-file .env \
  myusername/vigilis-app:latest
```

## 3. Verify Deployment

Once running, access the application at `http://<server-ip>:8000`.

To view Prometheus metrics:
`http://<server-ip>:8000/metrics`
