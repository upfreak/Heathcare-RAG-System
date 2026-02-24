# FHIR RAG Healthcare AI - Makefile
# Component 6: Deployment and Documentation

.PHONY: help build run test all stop logs clean docker-build docker-run docker-test

# Default target
help: ## Show this help message
	@echo "FHIR RAG Healthcare AI - Deployment Commands"
	@echo ""
	@echo "Available commands:"
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  %-15s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

# Docker commands
docker-build: ## Build Docker image
	@echo "Building Docker image..."
	docker build -t healthcare-rag-ai .

docker-run: ## Run application in Docker
	@echo "Running application in Docker..."
	mkdir -p data logs
	docker-compose up -d healthcare-rag-ai

docker-test: ## Run tests in Docker
	@echo "Running tests in Docker..."
	mkdir -p test_reports
	docker-compose --profile test run --rm test-runner

docker-logs: ## Show Docker container logs
	docker-compose logs -f healthcare-rag-ai

docker-stop: ## Stop Docker containers
	docker-compose down

docker-clean: ## Clean Docker resources
	docker-compose down -v --rmi all
	docker system prune -f

# Direct commands (without Docker)
install: ## Install Python dependencies
	pip install -r requirements.txt

run-local: ## Run application locally
	python demo.py

test-local: ## Run tests locally
	python run_component5_tests.py

# Combined commands
build: docker-build ## Build Docker image (alias)

run: docker-run ## Run application (alias)

test: docker-test ## Run tests (alias)

all: docker-build docker-run ## Build and run complete system
	@echo "Waiting for startup..."
	@sleep 10
	@echo "Running tests..."
	$(MAKE) docker-test

stop: docker-stop ## Stop all services (alias)

logs: docker-logs ## Show logs (alias)

clean: docker-clean ## Clean all resources (alias)

# Development helpers
lint: ## Run code linting
	@echo "Running code linting..."
	python -m flake8 src/ tests/ --max-line-length=100 --ignore=E501,W503 || echo "Linting completed with warnings"

format: ## Format code with black
	@echo "Formatting code..."
	python -m black src/ tests/ || echo "Black not installed, skipping formatting"

# Deployment validation
validate-deployment: ## Validate deployment setup
	@echo "Validating deployment setup..."
	@test -f Dockerfile && echo "✓ Dockerfile present" || (echo "✗ Dockerfile missing" && exit 1)
	@test -f docker-compose.yml && echo "✓ docker-compose.yml present" || (echo "✗ docker-compose.yml missing" && exit 1)
	@test -f requirements.txt && echo "✓ requirements.txt present" || (echo "✗ requirements.txt missing" && exit 1)
	@test -x deploy.sh && echo "✓ deploy.sh is executable" || (echo "✗ deploy.sh not executable" && exit 1)
	@echo "✓ Deployment setup validated"

# Health check
health-check: ## Check system health
	@echo "Running health checks..."
	@python -c "import sys; sys.path.insert(0, 'src'); from config import *; print('✓ Configuration loaded')" 2>/dev/null || (echo "✗ Configuration failed" && exit 1)
	@python -c "import pandas, numpy; print('✓ Core dependencies available')" 2>/dev/null || (echo "✗ Core dependencies missing" && exit 1)
	@echo "✓ Health check passed"
