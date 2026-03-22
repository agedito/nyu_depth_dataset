.PHONY: up build down update logs ps

PORT ?=

ifeq ($(OS),Windows_NT)
    ifneq ($(strip $(PORT)),)
        RUN_UP = cmd /C "set PORT=$(strip $(PORT))&& docker compose up -d"
        RUN_DOWN = cmd /C "set PORT=$(strip $(PORT))&& docker compose down"
    else
        RUN_UP = docker compose up -d
        RUN_DOWN = docker compose down
    endif
else
    ifneq ($(strip $(PORT)),)
        RUN_UP = PORT=$(strip $(PORT)) docker compose up -d
        RUN_DOWN = PORT=$(strip $(PORT)) docker compose down
    else
        RUN_UP = docker compose up -d
        RUN_DOWN = docker compose down
    endif
endif

up:
	@echo Starting service
	@$(RUN_UP)

build:
	@echo Building Docker image
	@docker compose build

down:
	@echo Stopping and removing containers
	@$(RUN_DOWN)

update:
	@echo Rebuilding and restarting service
	@$(RUN_DOWN)
	@docker compose build --no-cache
	@$(RUN_UP)

logs:
	@docker compose logs -f

ps:
	@docker compose ps