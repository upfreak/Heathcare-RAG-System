#!/bin/bash

# FHIR RAG Healthcare AI - Deployment Script
# Component 6: Deployment and Documentation

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_step() {
    echo -e "${BLUE}[STEP]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_service() {
    echo -e "${BLUE}[SERVICE]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Docker is installed
check_docker() {
    if ! command -v docker &> /dev/null; then
        print_error "Docker is not installed. Please install Docker first."
        exit 1
    fi

    if ! command -v docker-compose &> /dev/null; then
        print_error "Docker Compose is not installed. Please install Docker Compose first."
        exit 1
    fi

    print_success "Docker and Docker Compose are installed"
}

# Build the Docker image
build_image() {
    print_step "Building FHIR RAG Healthcare AI Docker image..."

    # Get image size estimate
    echo "Estimating image size..."
    docker build --no-cache --progress=plain . 2>&1 | tee build.log

    if [ $? -eq 0 ]; then
        print_success "Docker image built successfully"

        # Check image size
        IMAGE_SIZE=$(docker images healthcare-rag-ai --format "table {{.Size}}" | tail -n 1)
        print_success "Image size: $IMAGE_SIZE"

        # Check if size is under 5GB
        SIZE_BYTES=$(docker inspect healthcare-rag-ai | grep -o '"Size":[0-9]*' | cut -d':' -f2)
        SIZE_GB=$((SIZE_BYTES / 1024 / 1024 / 1024))

        if [ $SIZE_GB -lt 5 ]; then
            print_success "Image size is under 5GB limit ($SIZE_GB GB)"
        else
            print_warning "Image size exceeds 5GB limit ($SIZE_GB GB)"
        fi
    else
        print_error "Failed to build Docker image"
        exit 1
    fi
}

# Run the containers
run_container() {
    print_step "Starting FHIR RAG Healthcare AI microservices..."

    # Create data directories if they don't exist
    mkdir -p data logs

    # Start LLM service first
    print_service "Starting LLM service..."
    docker-compose up -d llm-service

    # Wait for LLM service to be healthy
    print_service "Waiting for LLM service to be healthy..."
    for i in {1..30}; do
        if docker-compose ps llm-service | grep -q "healthy"; then
            print_success "LLM service is healthy"
            break
        fi
        echo "Waiting... ($i/30)"
        sleep 2
    done

    if ! docker-compose ps llm-service | grep -q "healthy"; then
        print_error "LLM service failed to become healthy"
        docker-compose logs llm-service
        exit 1
    fi

    # Start main application
    print_service "Starting main application..."
    docker-compose up -d healthcare-rag-ai

    # Wait for main application to be healthy
    print_service "Waiting for main application to be healthy..."
    for i in {1..20}; do
        if docker-compose ps healthcare-rag-ai | grep -q "healthy"; then
            print_success "Main application is healthy"
            break
        fi
        echo "Waiting... ($i/20)"
        sleep 2
    done

    if [ $? -eq 0 ]; then
        print_success "Microservices started successfully"

        # Show service status
        print_step "Service Status:"
        docker-compose ps

        print_step "Application logs (last 20 lines):"
        docker-compose logs --tail=20 healthcare-rag-ai

        print_step "LLM Service logs (last 10 lines):"
        docker-compose logs --tail=10 llm-service
    else
        print_error "Failed to start microservices"
        docker-compose logs
        exit 1
    fi
}

# Run tests in container
run_tests() {
    print_step "Running test suite in container..."

    docker-compose --profile test run --rm test-runner

    if [ $? -eq 0 ]; then
        print_success "All tests passed"
    else
        print_error "Some tests failed"
        exit 1
    fi
}

# Show usage
show_usage() {
    echo "FHIR RAG Healthcare AI - Deployment Script"
    echo ""
    echo "Usage: $0 [COMMAND]"
    echo ""
    echo "Commands:"
    echo "  build      Build the Docker image"
    echo "  run        Run the application in Docker"
    echo "  test       Run the test suite in Docker"
    echo "  all        Build, run, and test"
    echo "  stop       Stop the running container"
    echo "  logs       Show container logs"
    echo "  clean      Remove containers and images"
    echo "  help       Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 build    # Build the Docker image"
    echo "  $0 run      # Run the application"
    echo "  $0 all      # Complete deployment pipeline"
}

# Stop containers
stop_containers() {
    print_step "Stopping containers..."
    docker-compose down
    print_success "Containers stopped"
}

# Show logs
show_logs() {
    print_step "Showing container logs..."
    docker-compose logs healthcare-rag-ai
}

# Clean up
clean_up() {
    print_step "Cleaning up Docker resources..."
    docker-compose down -v --rmi all 2>/dev/null || true
    docker system prune -f 2>/dev/null || true
    print_success "Cleanup completed"
}

# Main script logic
main() {
    case "${1:-help}" in
        build)
            check_docker
            build_image
            ;;
        run)
            check_docker
            run_container
            ;;
        test)
            check_docker
            run_tests
            ;;
        all)
            check_docker
            build_image
            run_container
            sleep 15  # Wait for microservices startup
            run_tests
            ;;
        stop)
            stop_containers
            ;;
        logs)
            show_logs
            ;;
        clean)
            clean_up
            ;;
        help|--help|-h)
            show_usage
            ;;
        *)
            print_error "Unknown command: $1"
            echo ""
            show_usage
            exit 1
            ;;
    esac
}

# Run main function with all arguments
main "$@"
