# StudyMind

AI-powered second brain for students with subject-scoped RAG, document citations, quizzes, flashcards, summaries, weak-topic tracking and study planning.

## Requirements

Docker Desktop

## Setup

1. Copy `.env.example` to `.env`.
2. Add an OpenAI-compatible API key and model.
3. Run `docker compose up --build`.
4. Open `http://localhost:3000`.

The application starts MongoDB, Qdrant, the Python AI service, the Express API and the Next.js frontend.
