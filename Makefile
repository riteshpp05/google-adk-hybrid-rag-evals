.PHONY: up down logs test eval eval-live e2e build

up:
	docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f

build:
	docker compose build

test:
	cd backend && pytest -v && ruff check app tests
	cd evals && pytest -v -m "not live_eval"

eval:
	python -m evals.run_evals

eval-live:
	cd evals && RUN_LIVE_EVALS=1 pytest -v -m live_eval

e2e:
	cd frontend && npm run test:e2e
