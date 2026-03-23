.PHONY: up build down update logs ps download remove

PORT    ?=
OUT_DIR ?= nyu_test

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

remove:
	@echo Removing container and image
	@$(RUN_DOWN)
	-docker rmi nyu-dataset:latest

download: remove
	@echo Starting service
	@$(RUN_UP)
	@docker compose exec nyu-dataset python3 /app/scripts/prepare_nyu.py --out /data/$(strip $(OUT_DIR))
	$(MAKE) remove
