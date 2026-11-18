# weight-space-env — episodic meta-learning

Среда для обучения LLM выбирать **способ адаптации маленькой модели к новой задаче**: по нескольким примерам подобрать обучение, запросить дополнительные метки, исправить веса или остановиться. Исходный Weight-Space Programming сохранён как один из backend-режимов.

## Общий meta-env: 22 семейства и смесь механизмов адаптации

Теперь доступны четыре рабочих backend: `supervised` (4 семейства MLP), `llm_student` (4 семейства настоящего inner LoRA), `policy_repair` (reach/stabilize) и новый `agent` (12 семейств активных экспериментов). Backend `mixture` объединяет их для одного LLM-контроллера. Это число встроенных синтетических семейств, не заявление о максимальном покрытии отрасли или уже обученном переносе.

Каталог без загрузки моделей:

```bash
.venv/bin/python -m weight_space_env.meta.cli catalog
```

Новый `agent` backend покрывает:

- `tool_calibration`: калибровку неизвестного аффинного инструмента.
- `symbolic_translation`: изучение нового соответствия символов и перевод новых слов.
- `boolean_rule`: активное выяснение скрытого XOR-правила.
- `causal_intervention`: вмешательства при confounded наблюдениях x=z.
- `system_identification`: выбор экспериментов для идентификации динамики.
- `preference_learning`: изучение предпочтений по попарным сравнениям.
- `contextual_bandit`: исследование действий в разных контекстах.
- `change_point_bandit`: адаптацию после смены наград.
- `memory_retrieval`: приобретение соответствий key/value и перенос фактов между попытками.
- `program_induction`: поиск композиции операторов строкового DSL.
- `hidden_navigation`: изучение семантики действий и оценку движения к новым целям.
- `budget_allocation`: изучение полезностей и оценку распределения ресурсов при новых ограничениях.

В последних двух задачах planner фиксирован: BFS/knapsack используют найденную модель, а метаагент учится выбирать эксперименты и подгонять эту модель. Navigation score оценивает реальный closed-loop rollout под скрытыми переходами и эффективность относительно кратчайшего пути; allocation score — фактическую полезность допустимого распределения относительно oracle на том же бюджете. Это не обучение произвольного планировщика с нуля.

### Протокол активного метаобучения

```json
{"action":{"op":"probe","id":0},"memory":"Сохранить наблюдённое соответствие и выбрать следующий эксперимент."}
```

`probe` выполняет эксперимент из публичного меню; `deploy` устанавливает гипотезу/политику по `model_contract`. `reset` возвращает исходную гипотезу, сохраняя наблюдения, probe clock и потраченные ресурсы; `stop` завершает попытку. Ни пользовательский Python, ни произвольные shell/API-вызовы не исполняются. Гипотезы имеют разные схемы: коэффициенты, маски, перестановки, таблицы действий, значения, программы.

Hidden parameters и query inputs отсутствуют в observation. Доступны начальные примеры, результаты оплаченных экспериментов и агрегированная оценка на отдельном feedback-наборе. Public menu и классы моделей заданы контрактом задачи; это ограниченные black-box задачи с известной структурой, не произвольные реальные API. Пробы не обновляют deploy автоматически. Private query оценивается после всех попыток, как и для learner backends.

Нестационарная задача всегда оценивается на **финальном** режиме, независимо от числа проб: остановка до смены режима не выбирает более лёгкий query. Public feedback до смены отражает только текущий режим, без преждевременного доступа к будущим наградам. При повторной попытке среда и clock сбрасываются; память может сохранить изученные правила. В retrieval можно задать probe budget меньше числа неизвестных ключей, чтобы память между попытками давала измеримую пользу.

Baseline `agent_information_gain` фильтрует конечный класс гипотез по публичным наблюдениям и выбирает наиболее информативный эксперимент. Для retrieval он сохраняет только реально открытые значения. `agent_random` выбирает случайные эксперименты, `agent_greedy` раньше deploy-ит текущую гипотезу. Это алгоритмические baselines с известной структурой наших задач, не результаты обучения Qwen. SFT teacher для agent работает closed-loop: память содержит уже известную модель/факты и может сократить вторую попытку. Candidate classes и teacher не получают latent/query labels.

### Смеси backend и запуск

Имена в mixture квалифицированы: `agent/boolean_rule`, `supervised/affine`, `llm_student/knowledge`, `policy_repair/reach`. `backend_options.backends` задаёт реальные бюджеты, разрешённые действия и параметры каждого backend. Дочерние configs не могут менять split/seed или создавать рекурсивные mixtures. Curriculum cell overrides изменяют бюджет выбранного child, а отчёты используют именно фактические child caps.

Три конфигурации:

- `configs/qwen35_4b_agent_meta_lora_2x3090.json`: 12 быстрых CPU-семейств, две GPU заняты DDP-контроллерами.
- `configs/qwen35_4b_broad_meta_lora_2x3090.json`: 18 семейств agent/MLP/control, также DDP на двух GPU.
- `configs/qwen35_4b_full_meta_qlora_2x3090.json`: все 22 семейства, 44 curriculum cells; **один** QLoRA-контроллер на GPU0 и LoRA student на GPU1.

```bash
# CPU baselines: модель Qwen не загружается.
.venv/bin/python -m weight_space_env.meta.cli trial \
  --config configs/qwen35_4b_agent_meta_lora_2x3090.json \
  --baseline agent_information_gain --cases 24 --splits validation test_ood \
  --output-dir runs/agent-info-baseline
.venv/bin/python -m weight_space_env.meta.cli trial \
  --config configs/qwen35_4b_broad_meta_lora_2x3090.json \
  --baseline multitask_baseline --cases 18 --splits validation \
  --output-dir runs/broad-baseline

# Полная смесь: single-process launcher, без torchrun.
WSE_CONFIG=configs/qwen35_4b_full_meta_qlora_2x3090.json \
  bash scripts/train_student_3090.sh --stage sft --max-steps 100 --output-dir runs/full-meta-sft
WSE_CONFIG=configs/qwen35_4b_full_meta_qlora_2x3090.json \
  bash scripts/train_student_3090.sh --adapter runs/full-meta-sft --output-dir runs/full-meta-grpo
.venv/bin/python -m weight_space_env.meta.cli trial \
  --config configs/qwen35_4b_full_meta_qlora_2x3090.json --adapter runs/full-meta-grpo \
  --cells --cases 4 --splits test_id test_ood --output-dir runs/full-meta-eval
```

Для двух первых configs использовать DDP launcher `scripts/train_3090.sh` с соответствующим WSE_CONFIG из активированного окружения. Помещать два контроллера на full-mixture запрещено проверкой размещения: она видит и вложенный LLM backend. Скорость/VRAM этих конфигураций ещё не измерены на 3090.

`multitask_baseline` — public-only dispatcher: information-gain для agent, feedback-adjusted Adam для MLP, feedback-adjusted LoRA для student и noop для control. Он не называется единым сильным экспертом по всем доменам; для control нужен отдельный содержательный baseline. Dedicated learner pilot/recovery recipe остаётся отдельной командой и не переносится автоматически на mixtures.

В `backend_options.trial_overrides` конкретного child можно задать reward_mode, accuracy/cost/retention coefficients. Протокол памяти, feedback ablation и число попыток менять через child нельзя. Full mixture использует relative content-loss gain и retention penalty для LLM student, score gain для остальных. Advantages по-прежнему центрируются внутри task-group, а группы усредняются при внешнем update. Сырые rewards разных доменов не являются одной физической метрикой качества.

Метрики могут быть разными по доменам: например, exact-match есть у agent и включённого student evaluation, но отсутствует у regression/control. Сравнение требует одинаковой доступности метрик **на каждой паре задач**, а не наличия accuracy во всех доменах; число cases записывается для каждой метрики. `--feedback-mode frozen` замораживает агрегированную performance-оценку, но не скрывает результаты явно запрошенных probe/tool экспериментов.

При смене общего interaction contract нужны новые run/cache paths. Учёт структуры смеси и revision включён в checkpoints. Для реального вывода о метаобучении нужны Qwen-прогоны, сравнение с baselines, ID/OOD и ablation памяти; прохождение процедурных baselines и CPU-тестов подтверждает работоспособность среды, не качество обученного LLM.

## Robust adaptation: ненадёжные метки и сохранение прежних навыков

Новый opt-in конфиг — `configs/qwen35_4b_robust_meta_2x3090.json`: четыре семейства × два уровня × clean/noisy, всего 16 cells. Он добавляет проверку того, умеет ли контроллер курировать данные и адаптировать student с ограниченным ухудшением прежних навыков.

```bash
bash scripts/run_meta_recipe_3090.sh \
  --config configs/qwen35_4b_robust_meta_2x3090.json \
  --output-dir runs/robust-meta-recipe --pilot-cases 32 \
  --sft-steps 100 --rl-steps 200 --validation-cases 2
```

**Шум в support.** `backend_options.support_noise` в `[0,1]` задаёт долю испорченных support-ответов, округлённую до ближайшего целого числа примеров. Выбор позиций детерминирован отдельным RNG namespace и не меняет source, pool, feedback или query. Встроенные ошибки сохраняют тип ответа: другая метка класса/код, ошибочное поле JSON или символ преобразования. Флагов «эта метка неверная», индексов ошибок и отдельного текстового предупреждения только для noisy-задач в prompt нет. Во всех условиях data contract одинаковый: support непроверен, pool-ответы после `label` считаются доверенными, source — исходный материал.

Контроллер может исключать сомнительные примеры через `select`, запрашивать чистые pool-метки или создавать новые данные из source. `curated_lora` — сильный специализированный baseline: он проверяет ответы по публичным правилам четырёх процедурных форматов, отбирает согласованные dataset IDs, при отсутствии пригодных примеров использует доступные pool-метки. Он не получает feedback/query labels. Это ручной parser известных форматов, не универсальный factual verifier; для неизвестного внешнего source fallback — обычный LoRA baseline. Стратегия также включена в offline teacher и pilot (`source_filter`), поэтому SFT может содержать полезные `select`-действия. Сравнение с таким baseline показывает, что даёт обученная стратегия сверх знания шаблона среды.

**Retention probes.** `backend_options.retention_size=1..4` включает маленький фиксированный набор вопросов на базовые навыки. В JSONL можно указать собственный список `retention` из пар input/output, непересекающийся с task partitions. Эти примеры/ответы не попадают в snapshot, dataset, историю, memory или inner optimizer. Они оцениваются только после завершения всех попыток; baseline исходного student переиспользуется между кандидатами. Проверка проводится **без task context**, чтобы измерять изменение весов. Это ограниченный proxy сохранения навыков, не гарантия сохранения общих способностей LLM.

`trial.retention_weight` и `retention_tolerance` задают штраф:

```text
degradation = clip((L_ret_final - L_ret_initial) / max(L_ret_initial, loss_floor)
                   - retention_tolerance, 0, 1)
penalty = retention_weight * degradation
trial_return = weighted_task_gain - cost_weight * total_cost - weighted_retention_penalty
```

L_ret — content-only NLL. Улучшение retention не даёт дополнительного бонуса; небольшое ухудшение в пределах tolerance не штрафуется. При objective=last penalized retention относится к последней попытке; вычислительные затраты всех попыток по-прежнему входят в cost. В robust config weight=0.2, tolerance=0.02 — экспериментальные стартовые значения. Ненулевой retention reward требует probes; отсутствие набора не превращается в нулевой штраф. В prompt видны коэффициенты цели, но сами probes скрыты. Offline teacher выбирает действия только по feedback; pilot-fit может выбирать фиксированный рецепт по terminal training utility, уже учитывающей retention.

Отчёты содержат `retention.initial/final`, penalties по попыткам, `weighted_retention_penalty`, `retention_tokens` и время probes. Сравнения проверяют reward coefficients и полное cost/penalty accounting. Curriculum получает quality с вычетом retention penalty, без затрат ресурсов. Старые configs с weight=0 и без probes сохраняют прежнюю формулу reward.

**Pilot coverage.** Fit/holdout теперь чередуются **внутри каждой cell**: чистые/шумные или простые/сложные условия присутствуют в обеих частях. Требуется минимум два pilot-примера на cell: 16 для стандартного curriculum, 32 для robust. Это устраняет случай, когда fit состоял только из clean-cells, а holdout — только из noisy. Поле `pilot_partition` сохраняется в records.

Изменение task/prompt revision привязано к checkpoint/cache identity. Для нового режима использовать новый output-dir и новые SFT demonstrations; старый checkpoint не продолжается незаметно с другим контрактом наблюдений. Восстановление checkpoint, уже достигшего max_steps, теперь корректно завершает сохранение artifact без дополнительного optimizer update — это покрывает прерывание между последним checkpoint и финальным save.

Все эти механизмы проверяются на tiny-LM; качество Qwen и стоимость robust recipe на двух 3090 ещё не измерены.

## Training recipe: calibration → recovery SFT → multi-task meta-RL

`configs/qwen35_4b_meta_curriculum_2x3090.json` включает новый экспериментальный recipe. Он рассчитан на прежнее размещение: Qwen3.5-4B QLoRA на GPU0, Qwen3-0.6B LoRA на GPU1, **один процесс**. Context-действие выключено: исследуется именно адаптация весов. Качество и производительность на 3090 ещё не измерены; параметры ниже — стартовая гипотеза, не подтверждённый оптимум.

```bash
# Полный цикл, включая validation baselines и ablations.
bash scripts/run_meta_recipe_3090.sh \
  --output-dir runs/meta-recipe --pilot-cases 16 \
  --sft-steps 100 --rl-steps 200 --validation-cases 4
```

`--validation-cases` означает число **на каждую cell**. В готовом recipe восемь cells (четыре семейства × два уровня), поэтому default даёт 32 validation-задачи на метод. Финальные test_id/test_ood не используются автоматическим recipe. Три независимых training seeds и более крупный test нужны для выводов о выигрыше, особенно при широких confidence intervals.

**Pilot.** На train-задачах перебираются LR `[1e-4,3e-4,1e-3]` и обучение на support, source-grounded синтетике, раскрытых pool-метках или отфильтрованных по source данных, плюс noop. Каждая стратегия ограничена теми же budgets. Рецепт для каждой задачи выбирается по публичному feedback **до первого query scoring**. Лучший фиксированный рецепт выбирается на fit и проверяется на holdout, с покрытием каждой cell в обеих частях; сохраняются и общий рецепт, и варианты по семействам. Query даёт диагностику переноса, не участвует в per-task выборе. Pilot — train calibration, не окончательная проверка generalization.

Поля `informative_fraction` и `improvable_fraction` показывают долю задач с quality spread и положительным улучшением выше `curriculum.quality_spread_floor` (default 0.005). Recipe останавливается до дорогого controller training, если хотя бы одна доля ниже 0.25. Пороги меняются через `pilot_min_informative_fraction`/`pilot_min_improvable_fraction`; `--force` обходит диагностическую проверку для smoke/ablation. Отрицательный pilot — повод менять задачи, student или inner budget, а не доказательство невозможности метаобучения.

**Задачи.** Помимо knowledge/rewrite добавлены `classification` с новой category→label перестановкой и `extraction` с новой схемой переименования/выбора полей и каноническим JSON. Уровень `backend_options.difficulty=0|1|2` меняет число классов, полей, фактов или длину строк. OOD использует другие формулировки записей/запросов и более длинные преобразования. Это контролируемый перенос, не полноценный holdout произвольных реальных task families. JSONL backend остаётся способом добавить такие задачи.

**Диагностика.** Контроллер получает training loss до/после update, content-only training loss, норму градиента до clipping, норму изменения adapter, изменение feedback score и разрыв между feedback/train content losses. `training_tokens_per_example` помогает выбирать число шагов без превышения бюджета. Post-update training диагностика требует отдельного forward; его токены записываются как `diagnostic_tokens`, а не выдаются за бесплатные training steps. Примеры/ответы feedback и query по-прежнему скрыты.

**SFT.** Задачи равномерно покрывают cells. На 25% траекторий teacher сначала посещает состояние после агрессивного inner шага, затем выбирает корректирующий план по feedback. Агрессивный prefix **не становится SFT target**. Он не гарантированно вредный: цель — покрыть больше состояний. Teacher перебирает LR и стратегии с синтетикой, дополнительными метками и feedback-adjusted LR; в recipe сравнивает относительное улучшение content loss минус cost. Memory-label содержит только факты, известные до текущего действия. Демонстрации кэшируются в `sft_examples.json`; cache связан с конфигом, student fingerprint и teacher settings. Смена конфигурации требует нового cache path. Новый SFT LR — `2e-5`, начальный объём — 64 независимые задачи, не обещание достаточного обучения.

**RL.** `tasks_per_update=2`, `num_generations=4`, две попытки на trajectory. GRPO advantages центрируются **внутри каждой задачи**; loss равномерно усредняется по trajectory внутри задачи, затем по двум task groups. Все rollouts собираются до изменения policy, старые trajectories не переиспользуются после optimizer step. Нулевые группы не дают gradient, их доля логируется. `max_steps` теперь означает число batches task-groups, а `optimizer_steps` — выполненные updates. При `tasks_per_update=1` сохраняется прежняя схема.

`TaskCurriculum` сначала посещает каждую cell, затем использует EMA quality spread с 30% равномерной смеси. Он получает terminal quality **без cost/format penalties**; одинаковое качество при разных затратах не считается обучаемостью. Изменение среднего на свежих latent tasks — шумный drift proxy; опциональный `progress_weight` по умолчанию равен 0, а не выдаётся за измеренный learning progress. Это собственный небольшой scheduler по task cells, не полное воспроизведение ADS. Pilot может задать начальные приоритеты; принимать validation/test report или другой student/reward/cell specification запрещено. Scheduler/RNG сохраняются в checkpoint. `advantage_std_floor=0.02` ограничивает усиление маленьких различий rewards.

**Reward.** В новом recipe `trial.reward_mode="relative_loss"`: `g=clip((L_initial-L_final)/max(L_initial,0.1),-1,1)`, где L — mean content-token NLL без завершающего EOS. Terminal reward — weighted gain последней попытки минус стоимость **обеих** попыток. Старый `score_gain` остаётся default для прежних configs. `accuracy_weight` может смешать g с изменением greedy exact-match, но требует `query_exact_match=true` и дополнительных generate-вызовов. В готовом recipe accuracy_weight=0: accuracy считается отдельно на validation. Relative loss — proxy качества, не замена accuracy. Само вычитание task-constant baseline не меняет центрированные GRPO advantages.

**Validation.** Полный recipe сравнивает SFT-only и GRPO с фиксированными по семействам рецептами, выбранными на pilot-fit. Затем проверяет GRPO без памяти и с замороженным feedback. При frozen feedback initial aggregate metrics подставляются также в историю/summary memory; feedback-derived diagnostics скрываются. Training diagnostics остаются доступны: это ablation обновляемых feedback-метрик, не полного отсутствия информации о процессе обучения. Результаты и paired confidence intervals сохраняются в `status.json` и `validation/*/episodes.jsonl`.

Повторный запуск в ту же папку с тем же manifest переиспользует pilot и завершённые training stages; незавершённый GRPO продолжается из последнего checkpoint. Для изменения recipe нужен новый output-dir. `--force` не является доказательством достаточной обучаемости. CUDA speed/VRAM и победа над baseline требуют реального эксперимента.

Отдельные команды:

```bash
.venv/bin/python -m weight_space_env.meta.llm_cli pilot \
  --config configs/qwen35_4b_meta_curriculum_2x3090.json --cases 16 \
  --output-dir runs/calibration

# Uniform test evaluation по всем cells; cases — на cell.
.venv/bin/python -m weight_space_env.meta.cli trial \
  --config runs/meta-recipe/config.json --adapter runs/meta-recipe/grpo \
  --cells --cases 16 --splits test_id test_ood --exact-match --output-dir runs/meta-test

# Тот же checkpoint без обновляемого aggregate feedback.
.venv/bin/python -m weight_space_env.meta.cli trial \
  --config runs/meta-recipe/config.json --adapter runs/meta-recipe/grpo \
  --cells --cases 16 --splits test_id test_ood --exact-match \
  --feedback-mode frozen --output-dir runs/meta-test-frozen
```

## LLM обучает другую LLM: полный цикл

Backend **`llm_student`** подключает настоящий Hugging Face causal LM вместо MLP. Внешний Qwen-контроллер обучается через interactive GRPO/CISPO; внутренний student адаптируется через answer-only LoRA SFT. Это перенос идеи управления данными/обучением из [SEAL](https://arxiv.org/abs/2506.10943) на **отдельную** модель, не воспроизведение SEAL self-finetuning или результатов статьи. Генераторы адаптеров T2L/D2L, TinyLoRA и MuPACE в этот backend не включены.

Готовая конфигурация: `configs/qwen35_4b_llm_student_2x3090.json`. **GPU0 — Qwen3.5-4B QLoRA controller; GPU1 — Qwen3-0.6B LoRA student. Один процесс, без DDP.** Для student можно задать другой совместимый causal LM, rank, target modules, BF16/NF4 и device. Скорость и VRAM этих Qwen-конфигураций на двух 3090 ещё не измерены.

У student одна загруженная базовая модель. Кандидаты и повторные попытки хранят независимые CPU-копии только adapter и optimizer state; база не копируется и не загружается на каждом шаге. Adam moments сохраняются между действиями. Внутренние градиенты не проходят в контроллер. Микробатчи обрабатываются последовательно; vocabulary logits вычисляются только для нужного suffix, если модель поддерживает `logits_to_keep`. Dropout отключён для воспроизводимости кандидатов.

Начальный feedback переиспользуется с prototype и учитывается отдельно в `initialization_usage`; исходный query baseline кэшируется только при первом terminal scoring, после завершения попыток. Это сокращает повторные forward/generate вызовы без передачи query агенту. Счётчики query-вычислений отражают выполненные вызовы, а не число чтений кэша.

Контроллер видит описание, документ, support, доступный dataset, входы pool и агрегированный feedback. Он может:

- `synthesize`: создать пары `input/output` из публичного материала; цели могут быть ошибочными, автоматической подстановки oracle-ответов нет.
- `select`: выбрать dataset IDs для обучения; `train` также принимает собственные IDs, LR, AdamW/SGD, weight decay и число шагов.
- `label`: за бюджет открыть ответы выбранных pool-примеров.
- `context`: дать student документ/примеры без обновления весов, либо убрать контекст.
- `reset`: сбросить adapter, optimizer и context; затраты и созданный dataset не обнуляются. Между попытками всё состояние student/dataset сбрасывается до prototype, переносится только память контроллера.

```json
{"action":{"op":"synthesize","examples":[{"input":"What is the code of item_a?","output":"123"}]},"memory":"Создать короткие вопросы по фактам документа, затем проверить тюнинг."}
```

Данные разделены на support, платный pool, feedback и query. Ответы pool скрыты до `label`; feedback-примеры/ответы вообще не поступают контроллеру или optimizer. Все query-оценки отложены до завершения **всех** попыток. Основной dense score — среднее `exp(-mean answer-token NLL)` по примерам, включая EOS; это proxy качества, **не accuracy**. `--exact-match` дополнительно генерирует greedy-ответы на query и сохраняет настоящую exact-match accuracy. Query likelihood/accuracy не включаются в промежуточный prompt.

Есть бюджеты действий, optimizer steps, обработанных примеров, **непаддинговых training tokens**, созданных пар, запрошенных меток, размера публичного dataset и контекста. Токены prompt входят во внутренний training-token budget, хотя loss идёт только по ответам. Это счётчик токенов, не FLOPs: padding, разные архитектуры и generation имеют другую стоимость. Зарезервированные вычисления при неудачном update не возвращаются. Логи отдельно содержат training/feedback/query tokens, query generation tokens и время student; reward вычитает заданные стоимости действий, шагов, синтетики, меток и training tokens. Inference-time затраты измеряются, но не входят в reward как время/FLOPs.

Встроенные семейства: `knowledge` — новые факты и другие формулировки вопросов; `rewrite` — новая таблица замен/порядок символов. OOD меняет формулировки/длину строк; это узкий контролируемый OOD, не доказательство переноса на произвольные задачи. Baselines: `noop`, `fewshot`, `fixed_lora`, `random_data`, `source_synthesis`, `feedback_lora`. Они используют только публичные данные. `source_synthesis` — простая детерминированная генерация по фактам/переформулировка support; сильную LLM-генерацию данных без RL надо сравнивать отдельно как SFT-only controller.

**Два разных эксперимента:** combined config допускает context и может научить выбирать few-shot вместо тюнинга. Для исследования именно обновлений весов есть `configs/qwen35_4b_llm_student_weights_only_2x3090.json`, где context-действие выключено. Сравнения делаются **внутри** одного режима с одинаковыми task digests/caps; выводы о пользе тюнинга нельзя делать только из combined-результата. `fewshot` в weights-only режиме запрещён, а не подменяется noop.

### Обучение, оценка и экспорт student

Использовать новый single-process launcher; прежний `train_3090.sh` запускает два DDP-контроллера и не подходит этому размещению. Новый launcher автоматически использует `.venv/bin/python`, если он существует (`WSE_PYTHON` переопределяет).

```bash
# Cold start под новый контракт данных; демонстрации выбираются по feedback.
bash scripts/train_student_3090.sh --stage sft --max-steps 100 --output-dir runs/student-controller-sft
bash scripts/train_student_3090.sh --adapter runs/student-controller-sft --output-dir runs/student-controller-grpo

# Для weights-only эксперимента обе команды выполнять с этим WSE_CONFIG:
# WSE_CONFIG=configs/qwen35_4b_llm_student_weights_only_2x3090.json

# Одинаковые задачи/лимиты, baselines и точные ответы после адаптации.
.venv/bin/python -m weight_space_env.meta.llm_cli benchmark \
  --config configs/qwen35_4b_llm_student_2x3090.json --split validation --cases 16 \
  --exact-match --output-dir runs/student-baselines-val
.venv/bin/python -m weight_space_env.meta.cli trial \
  --config configs/qwen35_4b_llm_student_2x3090.json --adapter runs/student-controller-sft \
  --splits validation --cases 16 --exact-match --output-dir runs/student-sft-val
.venv/bin/python -m weight_space_env.meta.cli trial \
  --config configs/qwen35_4b_llm_student_2x3090.json --adapter runs/student-controller-grpo \
  --splits validation --cases 16 --exact-match --output-dir runs/student-grpo-val
.venv/bin/python -m weight_space_env.meta.cli compare \
  sft=runs/student-sft-val/episodes.jsonl grpo=runs/student-grpo-val/episodes.jsonl \
  --output runs/student-sft-vs-grpo.json

# Применить контроллер к одной новой задаче и сохранить адаптированного student.
.venv/bin/python -m weight_space_env.meta.llm_cli adapt \
  --config configs/qwen35_4b_llm_student_2x3090.json --adapter runs/student-controller-grpo \
  --family knowledge --split test_id --exact-match --output-dir runs/adapted-student
.venv/bin/python -m weight_space_env.meta.llm_cli predict \
  --student-adapter runs/adapted-student/student-adapter --question 'What is the code of item_...?'
```

`adapt` также принимает `--baseline source_synthesis` или `--plan path.json` с `{"plan":[...]}`. Экспорт содержит PEFT adapter, tokenizer и `adaptation.json` с нужным контекстом, dataset и идентификатором базы. Это не отдельная копия base LM; для загрузки нужны исходные веса. `predict --device cpu|cuda:1` меняет устройство. SFT teacher перебирает несколько коротких baseline-стратегий по feedback; это дополнительные offline-вычисления, не бюджет RL-агента и не гарантия оптимальной демонстрации. Resume проверяет конфиг, fingerprint student и hash внешнего файла задач.

Свои задачи: указать `meta_env.backend_options.tasks_path` на JSONL и задать `families` из файла. Каждая строка содержит `task_id`, `split`, `family`, `description`, `source`, `support`, `pool`, `feedback`, `query`. Четыре набора — списки `{"input":"...","output":"..."}`. ID глобально уникален, входы наборов внутри задачи не пересекаются; split задаётся явно и не подменяется случайным разбиением. Размеры наборов в файле авторитетны. Пример — `examples/text_tasks.jsonl`. Семантическое дублирование между разными внешними task IDs нужно исключать при подготовке данных.

Offline проверка без GPU/скачиваний:

```bash
.venv/bin/python examples/smoke_student.py
```

Она запускает настоящий inner LoRA, controller SFT, scripted outer GRPO update/resume, а затем stochastic generation крошечной случайной моделью. Scripted update проверяет plumbing, не on-policy качество; случайная модель обычно генерирует невалидный JSON, что честно даёт нулевые advantages. Эффективность обученного Qwen пока не установлена.

## Современный режим: interactive cross-episode meta-RL

Поиск первичных работ проверен **3 ноября 2026**. Реализована комбинация механизмов для нашей среды и LoRA, а не воспроизведение чужих benchmark-результатов.

**Что перенесено из статей:**

- [ORBIT](https://arxiv.org/abs/2602.04089), 3 февраля 2026, и [LaMer](https://arxiv.org/abs/2512.16848), preprint декабря 2025 / ICLR 2026: реальные feedback-conditioned trajectories и несколько попыток одной задачи. Наш reward — query improvement минус стоимость, а не success count их игровых benchmark.
- [Fast-Slow Training v3](https://arxiv.org/abs/2605.12484v3), первоначально 12 мая, обновление **14 октября 2026**: разделение быстрого текстового состояния и медленных весов. У нас task-scoped memory и LoRA; дополнительно реализован опциональный CISPO loss из Eq.4. GEPA population evolution и полный FST training recipe не воспроизводятся.
- [Meta-TTL v4](https://arxiv.org/abs/2604.00830v4), первоначально 1 апреля, обновление **28 сентября 2026**: linear W-AUC и BIS-inspired validation selection. Мы добавляем std floor и macro-family average; полный reflective meta-prompt search из статьи не реализован.

**Проверены также:** [Harness Learning](https://arxiv.org/abs/2609.35738), 28 сентября 2026 (близко к нашему typed action/plan DSL, но executable harness edits не портированы); [METTA](https://arxiv.org/abs/2610.31656), **22 октября 2026**, preprint (архитектурная neural memory для meta-RL, не вставлена в Qwen; наша текстовая память не называется реализацией METTA); [SEAL](https://arxiv.org/abs/2506.10943), 12 июня 2025 / v2 от 18 сентября (foundational update-directive подход; у нас LLM адаптирует другую маленькую модель, а не выполняет SEAL self-finetuning самой LLM).

В дополнительном поиске конца октября проверены [CaLLM](https://arxiv.org/abs/2610.36994), **27 октября 2026** (prototype-based routing к специализированным adapters), [In-Context Adapter Generation](https://arxiv.org/abs/2610.34413), **25 октября** (hypernetwork для audio-language models) и [Agent-Reflex](https://arxiv.org/abs/2610.17953), **13 октября** (reflection SFT и reflection-guided on-policy distillation). Их полные pipelines не реализованы: у нас пока нет банка специализированных LLM adapters, audio-backend или корпуса success/failure reflection pairs. Простая память не выдаётся за CaLLM/METTA, а наш SFT не называется ReSFT/ORPO. Это выбор применимых механизмов, не список заявлений о воспроизведении каждой свежей статьи.

### Реальное многошаговое обучение

В группе несколько on-policy language trajectories решают одну задачу. Каждая trajectory содержит две попытки с одинаковой скрытой функцией, начальными весами и данными. Между попытками learner, optimizer и раскрытые метки сбрасываются; переносится только ограниченная память:

```json
{"action":{"op":"train","steps":4,"lr":0.03,"optimizer":"adam"},
 "memory":"Запомнить предыдущий feedback и проверить, помог ли выбранный шаг."}
```

LLM выдаёт отдельный ответ после каждого feedback. Память заменяется целиком, ограничена `trial.memory_chars` и очищается при смене задачи. Токены памяти получают тот же trajectory advantage, поэтому её полезность обучается через последующее поведение. Полная история не накапливается: prompt содержит последнее публичное состояние, короткую историю и memory. Query scores вычисляются только после **всех** попыток и ни разу не вставляются в промежуточные наблюдения.

При `trial.objective="last"` reward использует query improvement последней попытки минус затраты **всех** попыток. Раннее исследование может окупиться поздним результатом, но не бесплатно. Есть uniform/late objectives. В отчёт входят learning curve и W-AUC с линейными весами 1,2,… и upper bound score=1.

Trainer семплирует при temperature=1, top-p=1, top-k=0. После сбора группы выполняется один update: returns центрируются внутри группы, clipping по умолчанию 0.2/0.28. Prediction targets — только assistant completions; support/feedback — условия, не labels. Каждая trajectory имеет одинаковый вес независимо от длины. Группы с одинаковыми returns пропускают optimizer step и отмечаются `zero_advantage_group`; это не считается обучением. `policy_objective="cispo"` вместо PPO clipping использует stop-gradient truncated importance weights. Это отдельная ablation, не заявление о лучшем качестве.

Interactive trainer реализован на PyTorch/Accelerate с отдельным replay каждого ответа; прежний TRL plan-level trainer сохраняется как baseline. Текстовые и multimodal input tensors воспроизводятся при расчёте log probabilities; image tokens остаются частью условий.

Для 2×3090 используется последовательный replay с microbatch 1 и `logits_to_keep`, где модель поддерживает этот аргумент. В GPU одновременно один replay graph; rollout buffers хранятся на CPU. По умолчанию beta=0, опциональный KL-reference получается отключением LoRA без второй копии 4B модели. Сохраняются только adapter, optimizer и RNG каждого rank. DDP синхронизируется на последнем backward каждого rank, включая разные длины trajectories. Логи содержат реальные optimizer steps, токены, calls, invalid/truncated responses, learning metrics и CUDA peak allocation. VRAM/скорость Qwen-4B на пользовательских GPU ещё не измерены.

### Запуск и проверки

Default `scripts/train_3090.sh` теперь — `configs/qwen35_4b_interactive_meta_lora_2x3090.json`. Для этого контракта нужен отдельный SFT cold start; прежний plan-SFT выдаёт другой JSON.

```bash
bash scripts/train_3090.sh --stage sft --max-steps 100 --output-dir runs/interactive-sft
bash scripts/train_3090.sh --adapter runs/interactive-sft --output-dir runs/interactive-grpo

WSE_CONFIG=configs/qwen35_4b_interactive_meta_qlora_2x3090.json \
  bash scripts/train_3090.sh --adapter runs/interactive-sft --output-dir runs/interactive-qlora
```

Для CISPO есть `configs/qwen35_4b_interactive_meta_cispo_qlora_2x3090.json`. Root `algorithm="interactive_grpo"` выбирает новый trainer. `max_steps` считает собранные группы, `optimizer_steps` — состоявшиеся updates. `--resume runs/.../checkpoint-N` восстанавливает state; `--adapter` начинает новый run с весов. `gradient_accumulation_steps` относится к SFT; interactive trainer накапливает loss по всей группе trajectories.

```bash
# Одинаковые validation cases для SFT-only и GRPO.
wse-meta trial --config configs/qwen35_4b_interactive_meta_lora_2x3090.json \
  --adapter runs/interactive-sft --cases 64 --splits validation --output-dir runs/trial-sft-val
wse-meta trial --config configs/qwen35_4b_interactive_meta_lora_2x3090.json \
  --adapter runs/interactive-grpo --cases 64 --splits validation --output-dir runs/trial-grpo-val
wse-meta select --expert runs/trial-sft-val/episodes.jsonl \
  --candidate runs/trial-grpo-val/episodes.jsonl --history runs/selection-history.json

# Итоговые test-наборы после выбора checkpoint.
wse-meta trial --config configs/qwen35_4b_interactive_meta_lora_2x3090.json \
  --adapter runs/interactive-grpo --cases 64 --splits test_id test_ood --output-dir runs/trial-memory
wse-meta trial --config configs/qwen35_4b_interactive_meta_lora_2x3090.json \
  --adapter runs/interactive-grpo --memory-mode none --cases 64 --splits test_id test_ood --output-dir runs/trial-none
wse-meta compare none=runs/trial-none/episodes.jsonl memory=runs/trial-memory/episodes.jsonl \
  --output runs/trial-ablation.json
```

`--memory-mode summary` — детерминированная память из наблюдённых фактов; `--baseline noop|adam|feedback_adam` запускает trial protocol без LLM. Для base baseline убрать `--adapter`. Сравнение проверяет одинаковые задачи, private samples, начальные модели и суммарные resource caps; выбор памяти — метод ablation. Query остаётся скрытым во всех режимах.

`wse-meta select` масштабирует оба кандидата общей исторической standard deviation на каждой validation-задаче и macro-усредняет семейства. При короткой/постоянной истории std floor=0.05. История привязана к digest задачи и числу попыток. Train/test split запрещены; веса автоматически не заменяются. Выбор checkpoint — не обучение meta-prompts по полному Meta-TTL recipe.

SFT teacher использует только support/feedback; память в labels содержит известные на момент ответа факты. Для optimizer/backward/resume/DDP есть `examples/interactive_fixture.py` со **scripted, не on-policy** ответами. Он проверяет реальный ненулевой LoRA update и синхронизацию на разных длинах trajectories, не качество обучения. Stochastic tiny-LM smoke обычно даёт невалидный JSON и нулевые advantages. Эффективность Qwen после training требует GPU-эксперимента.

## Plan-level baseline: learn to learn

В каждом эпизоде создаются новая скрытая целевая функция, новая маленькая MLP и независимые наборы данных:

- **Support:** входы и метки доступны агенту и внутреннему SGD/Adam.
- **Pool:** входы видны; метки открываются только платным действием `label` и добавляются в support.
- **Feedback:** отдельная выборка; доступны только агрегированные loss/score. Её примеры не используются внутренним optimizer.
- **Query:** новые скрытые примеры для итоговой оценки обобщения. Агент их не видит. `finish()` завершает эпизод; после него адаптация запрещена.

Внешние метапараметры — LoRA-адаптер LLM. Внутренние веса маленькой модели и состояния её optimizer создаются заново на каждый эпизод. Цель внешнего обучения — улучшение query score после адаптации минус затраты. Здесь не реализованы higher-order MAML/Reptile: основной внешний алгоритм — RL текстового агента. Внутренние gradient updates отделены от внешнего autograd-графа.

Backend `supervised` включает четыре семейства с **неизвестными параметрами**, которые не печатаются в prompt:

- `affine`: few-shot регрессия новой аффинной функции.
- `sinusoid`: новая амплитуда, частота и фаза; прочие координаты — отвлекающие признаки.
- `classification`: новые границы классов и новое соответствие class IDs в каждом эпизоде.
- `dynamics`: идентификация модели `state, control → next_state` по переходам.

Маленькая модель — linear или MLP с произвольными input/output/hidden dimensions, tanh в скрытом слое и линейным выходом. Для classification используются logits и cross-entropy; для regression — MSE. Score равен `1/(1+loss)`; accuracy классификации сохраняется отдельно. Не смешивать loss разных семейств при интерпретации результатов: отчёт содержит отдельные группы по семействам.

Backend `policy_repair` подключает прежние control-envs: support — наблюдённые переходы и поведение, feedback — публичные rollouts, query — новые private initial states. Он разрешает `edit` и `stop`; градиентное обучение policy не включается автоматически. Этот backend также поддерживает картинки поведения для Qwen VLM. Для supervised image tasks нужен отдельный backend с изображениями; произвольные CNN/датасеты пока не поставляются.

## Контракт действий и GRPO

Интерактивная `MetaSession.step()` принимает одно действие:

```json
{"op":"train","steps":4,"lr":0.03,"optimizer":"adam","scope":"head"}
```

Другие действия:

```json
{"op":"edit","updates":[{"index":0,"delta":-0.1}]}
{"op":"label","ids":[0,3]}
{"op":"reset"}
{"op":"stop"}
```

`train` может выбирать SGD/Adam, learning rate, L2 weight decay, все параметры/только выходной слой и индексы доступных support-примеров. Adam moments сохраняются между вызовами; `reset` возвращает начальные веса и очищает moments, сохраняя потраченные ресурсы и уже полученные метки. Действия являются JSON-данными, произвольный Python не выполняется.

Отдельно ограничены число действий, gradient steps, число обработанных training examples и запрашиваемых меток. Один gradient step на N примерах тратит N единиц example budget. Невалидное действие расходует ход и штраф; отложенные/неуспешные вычисления не дают бесплатного возврата бюджета. Эти единицы не являются измерением FLOPs. Для LLM evaluation отдельно сохраняются число вызовов, prompt/completion tokens и время генерации; meta cost не включает стоимость внешней LLM.

**Новый GRPO обучается на целом плане адаптации**:

```json
{"plan":[
  {"op":"label","ids":[0,3]},
  {"op":"train","steps":4,"lr":0.03,"optimizer":"adam"},
  {"op":"train","steps":4,"lr":0.01,"optimizer":"adam","scope":"head"}
]}
```

Группа GRPO получает идентичные начальные эпизоды. Каждый план исполняется на отдельной копии; reward равен `10 * (final_query_score - initial_query_score - cost)`. Поэтому приобретение данных может окупиться дальнейшим обучением. Query train-задач используется только **внешним** reward после плана; query validation/test-задач не участвует в training. Невалидный формат целого плана получает отдельный отрицательный format penalty. Невалидные действия внутри разобранного плана учитываются по обычной системе затрат.

Это **open-loop plan-level GRPO**: LLM генерирует весь план одним ответом и не получает feedback между его действиями. Интерактивный cross-episode trainer описан выше и включается отдельным config; `--interaction interactive` оставлен для single-episode baseline evaluation. Не приравнивать хороший результат на планах к обученной стратегии активного исследования.

SFT cold start выбирает планы по **feedback**, не query. Offline teacher сравнивает несколько learning rates/optimizer schedules и вариант с приобретением меток. Для policy repair использует прежнего teacher. Дополнительные вычисления SFT teacher отделены от бюджетов агента. Teacher не является гарантированным оптимумом; всегда сравнивать GRPO с SFT-only.

## Запуск общего meta-env на 2×3090

Установка окружения описана ниже; после установки:

```bash
# Plan-level baseline; default скрипта уже использует interactive config выше.
WSE_CONFIG=configs/qwen35_4b_general_meta_lora_2x3090.json \
  bash scripts/train_3090.sh --stage sft --max-steps 100 --output-dir runs/general-sft
WSE_CONFIG=configs/qwen35_4b_general_meta_lora_2x3090.json \
  bash scripts/train_3090.sh --adapter runs/general-sft --output-dir runs/general-grpo
```

Для NF4 QLoRA использовать `configs/qwen35_4b_general_meta_qlora_2x3090.json`. Для VLM в режиме ремонта policies — `configs/qwen35_4b_general_meta_repair_vlm_2x3090.json`. Root-поле `environment="meta"` маршрутизирует существующий `wse-grpo` в новый trainer. Старые конфиги без этого поля сохраняют прежнее поведение. GPU-память/скорость Qwen-4B здесь ещё не измерены.

Посмотреть публичную задачу и проверить baseline-стратегии без скачивания LLM:

```bash
wse-meta inspect --config configs/qwen35_4b_general_meta_lora_2x3090.json
wse-meta benchmark --config configs/qwen35_4b_general_meta_lora_2x3090.json \
  --episodes 64 --splits validation test_id test_ood --output-dir runs/general-baselines
```

Baselines: no adaptation, fixed SGD, fixed Adam, active-label acquisition + Adam и interactive Adam с уменьшением LR при ухудшении feedback. Им доступно только публичное наблюдение, без объекта эпизода или query tensors. Для других backend можно передать `--baselines noop` либо свой policy callback через Python API.

Оценка исходной LLM / SFT / GRPO с одинаковыми задачами и resource caps:

```bash
wse-meta evaluate --config configs/qwen35_4b_general_meta_lora_2x3090.json \
  --episodes 64 --splits test_id test_ood --output-dir runs/general-base-eval
wse-meta evaluate --config configs/qwen35_4b_general_meta_lora_2x3090.json \
  --adapter runs/general-sft --episodes 64 --splits test_id test_ood --output-dir runs/general-sft-eval
wse-meta evaluate --config configs/qwen35_4b_general_meta_lora_2x3090.json \
  --adapter runs/general-grpo --episodes 64 --splits test_id test_ood --output-dir runs/general-grpo-eval
wse-meta compare base=runs/general-base-eval/episodes.jsonl \
  sft=runs/general-sft-eval/episodes.jsonl grpo=runs/general-grpo-eval/episodes.jsonl \
  --output runs/general-comparison.json
```

Для shot/architecture/budget curves доступны overrides `--support-size`, `--hidden`, `--gradient-budget`, `--families`. Каждый сравниваемый метод должен быть запущен с одинаковыми overrides. Выбирать checkpoint на `validation`, сохранять `test_id` и `test_ood` для итоговой оценки. На OOD меняются диапазоны целевых функций и query-domain, для classification добавляется нелинейная граница; это составной distribution shift. Семейства, которых нет в train, можно проверить отдельным `--families`; качество переноса не предполагается заранее.

Отчёт сохраняет query gain, query loss/score, net meta return, затраты, запросы меток, gradient steps/examples и outer LLM usage. Сравнение проверяет digest всего начального эпизода, включая private данные, и одинаковые budget caps. Protocol `meta-learning-eval-v1` отделён от старого weight-editing evaluator. Confidence intervals приближённые, по задачам; для выводов об обучении нужны также независимые training seeds.

## API и расширение

```python
from weight_space_env.meta import MetaConfig, create_episode, execute_plan

episode = create_episode(MetaConfig(families=("affine",)), seed=7)
observation = episode.snapshot()
feedback = episode.step({"op": "label", "ids": [0, 1]})
feedback = episode.step({"op": "train", "steps": 4, "lr": 0.03, "optimizer": "adam"})
result = episode.finish()  # terminal query evaluation; дальнейшие step запрещены
```

`register_task(name, factory)` добавляет семейство supervised-задач: factory `(MetaConfig, seed) → MetaTask`. `MetaTask` содержит четыре раздельных `Dataset(x,y)`; можно переопределить loss/metrics. Использовать воспроизводимые RNG streams и не включать private-generating parameters в description.

`register_backend(name, factory)` подключает другой learner/environment через `Episode` protocol: `snapshot`, `step`, `finish`, `clone`, а также config/family/fingerprint/done/actions_used/events. Snapshot должен содержать общие feedback.score, costs.total и budgets; finish — query metrics, query_gain, meta_return, counters и cost по схеме встроенных backend. Для VLM backend дополнительно предоставляет `images()`. Специфические параметры можно хранить в `MetaConfig.backend_options`. Backend отвечает за ресурсы и защиту query; регистрируемые callbacks — доверенный Python-код. Изоляция private данных гарантируется JSON-интерфейсом агента, а не security sandbox для произвольных пользовательских callbacks.

Есть `gym.make("MetaLearning-v0")` с текстовыми observations/actions. В Gym промежуточный reward использует feedback shaping, а в terminal шаге добавляется корректировка: сумма rewards равна query gain минус затраты. Query-метрики появляются в `info` только после завершения адаптации.

Offline smoke с настоящими PEFT и TRL, без скачивания моделей:

```bash
python examples/smoke_meta.py
pytest -q
```

Tiny random LM в smoke не демонстрирует способность к металёрнингу: её планы обычно невалидны, GRPO-группы имеют нулевой advantage. Smoke проверяет кодовый путь SFT → adapters → GRPO и terminal query reward. Качество Qwen надо измерять отдельным запуском на GPU.

## Исходный Weight-Space Programming режим

Обучение **текстовой LLM / VLM редактировать веса другой нейросети** по описанию задачи и feedback. Основной путь: Qwen3.5-4B → LoRA / QLoRA → GRPO → JSON-правка маленькой policy → измеренный reward. Вдохновлено [Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/).

Это рабочий начальный исследовательский стенд. Внешняя модель учится через RL, внутренние policies меняются непосредственно в пространстве весов, без внутреннего optimizer или backpropagation.

## Среда для проверки обобщения

Weight-editing эксперимент использует `suite="generalization"`: policy `4→8→2` (58 параметров), ремонт повреждённых контроллеров, случайные плотные hidden features, перестановки и смены знаков скрытых нейронов. Для прежнего trainer явно выбрать `WSE_CONFIG=configs/qwen35_4b_meta_lora_2x3090.json`. Старый `suite="legacy"` сохранён для совместимости и дешёвых sanity checks. Команды ниже описывают этот отдельный режим; default скрипта уже переключён на общий meta-env выше.

Новая физика включает абсолютную цель, повёрнутые оси действий с разной силой, ветер, связанную пружину, разные стоимости координат/скорости/усилия и timestep. Параметры публичны: задача редактора — реализовать или восстановить подходящую policy, а не угадывать скрытую физику. В prompt добавлены четыре настоящих перехода `state → action → next_state` из той же оценки policy. Кадры VLM используют тот же симулятор; график центрирован на цели.

`initialization="repair"` создаёт полезный аналитический контроллер, кодирует его в небольшой MLP и повреждает веса. Это **конструктивно созданные** policies, а не банк PPO-checkpoints. Можно выбрать `random` или `mixed`. Тип повреждения, исходные исправные веса и перестановка в prompt не передаются. Плотный базис использует все hidden units; редактор не может полагаться на первые четыре специальных нейрона. Это всё ещё узкое семейство MLP, не произвольные архитектуры.

В generalization score равен `1/(1+mean_cost)`, а не `exp(-mean_cost)`: у сильно испорченных policies reward не должен схлопываться к машинному нулю. Reward по-прежнему равен улучшению score минус стоимость правки. Изменение шкалы относится только к новому suite; старые PPO-результаты ниже относятся к legacy.

Разделены четыре распределения:

- `train`: ограниченные углы актуации ±0.65 радиана, цели около нуля; повреждения bias drift, output sign и sparse noise.
- `validation`: та же поддержка параметров, отдельное воспроизводимое RNG-пространство. Использовать для выбора checkpoint/LR/rank.
- `test_id`: ещё одно отдельное RNG-пространство с прежними диапазонами.
- `test_ood`: углы по модулю 1.2–1.9 радиана, более слабые приводы и дальние цели, и **другие** повреждения: sensor sign и feature dropout. Этот тест одновременно меняет несколько факторов; он не позволяет приписать разницу одному конкретному фактору.

Даже одинаковые числовые seed в разных split не создают одинаковые задачи. SFT/GRPO отказываются обучаться на split, отличном от `train`. Отдельно есть проверка смены hidden width 8→16 и парные оценки исходной/переставленной сети: обе сети до правок вычисляют одну функцию. `permute_hidden` перемещает входную строку, bias и выходной столбец вместе; `sign_symmetry` меняет их знаки с учётом нечётности tanh.

Для начала training prefixes ограничены 0–2 случайными правками (`prefix_steps_max=2`), чтобы не превращать почти каждый SFT-пример в разрушенную до неузнаваемости сеть. Позднее можно поднять предел до `edit_budget-1`. Это curriculum по состояниям, не multi-turn GRPO.

SFT teacher поддерживает MLP: по публичной физике и текущему hidden-базису строит PD-контроллер через алгебру матриц весов, затем **offline** сравнивает набор одиночных правок и одну правку до четырёх весов. Дополнительные teacher evaluations — вычисления генерации SFT-меток, они не входят в бюджет агента и не используются внутри GRPO reward или private evaluation. No-op выбирается, если полезного кандидата не найдено. Это сильный специализированный teacher, не демонстрация универсального weight reasoning.

Быстрый benchmark до запуска LLM:

```bash
wse-suite --config configs/qwen35_4b_meta_lora_2x3090.json \
  --episodes 64 --symmetry-pairs --output-dir runs/meta-suite
wse-suite --config configs/qwen35_4b_meta_lora_2x3090.json \
  --episodes 64 --hidden 16 --symmetry-pairs --output-dir runs/meta-width16
```

Стратегии: `no_edit`, `random`, фиксированный старый контроллер `fixed`, учитывающий публичную физику и hidden-базис `pd`, и gradient-free `hillclimb`. У всех одинаковый бюджет rollout queries. Hillclimb не получает бесплатного отката весов: возврат к предыдущему кандидату расходует следующую ограниченную правку. Итоговый score всегда оценивает финальные веса, а не выбранный задним числом лучший private результат.

Пример эксперимента base / SFT / GRPO на **одинаковом** отложенном наборе:

```bash
WSE_CONFIG=configs/qwen35_4b_meta_lora_2x3090.json bash scripts/train_3090.sh --stage sft --max-steps 100 --output-dir runs/meta-sft
WSE_CONFIG=configs/qwen35_4b_meta_lora_2x3090.json bash scripts/train_3090.sh --adapter runs/meta-sft --output-dir runs/meta-grpo

wse-rollout --config configs/qwen35_4b_meta_lora_2x3090.json \
  --split test_id --episodes 64 --output-dir runs/meta-base-eval
wse-rollout --config configs/qwen35_4b_meta_lora_2x3090.json \
  --adapter runs/meta-sft --split test_id --episodes 64 --output-dir runs/meta-sft-eval
wse-rollout --config configs/qwen35_4b_meta_lora_2x3090.json \
  --adapter runs/meta-grpo --split test_id --episodes 64 --output-dir runs/meta-grpo-eval

wse-compare base=runs/meta-base-eval/episodes.jsonl \
  sft=runs/meta-sft-eval/episodes.jsonl grpo=runs/meta-grpo-eval/episodes.jsonl \
  --output runs/meta-comparison.json
```

Повторить с `--split test_ood`, `--hidden 16`, а также `--representation original` / `--representation symmetry` в отдельных output dirs. Прямое сравнение разных representations через `wse-compare` специально запрещено: там различаются начальные веса. Для анализа устойчивости использовать парные case seed из двух representation-групп и сравнивать прибавку каждого редактора. У `wse-suite --symmetry-pairs` эти группы уже включены.

`wse-compare` сверяет case IDs, digest параметров/начальных весов/probes/private samples/конфига, edit budget и число queries. Он не сопоставит случайно разные задачи и не сравнит короткий прогон с длинным. В отчёте — парная разница final scores, доля улучшений и приближённый 95% CI, отдельно по split/task/representation. Нужны десятки задач на ячейку и несколько training seeds; маленький smoke не является статистическим подтверждением обучения. Новый протокол `weight-space-eval-v2` несовместим со старыми JSONL без идентификаторов.

## Запуск на 2×RTX 3090

Python 3.10+, Linux, совместимый NVIDIA driver. Создать обычную изолированную venv, без `--system-site-packages`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -e '.[llm,qlora,dev]'
pytest -q
```

Версии Transformers 5.2.0, TRL 0.27.2 и PEFT 0.18.1 закреплены для воспроизводимости. Старый Transformers 4.x не подходит для Qwen3.5. vLLM не требуется; несовместимый глобальный vLLM может ломать импорт TRL, поэтому нужна чистая venv. Первый запуск скачает Qwen с Hugging Face.

Рекомендуемый первый эксперимент: generalization suite, текстовые наблюдения, BF16 LoRA rank 16, attention + DeltaNet + MLP; vision encoder и embeddings заморожены. DDP держит отдельную копию базовой модели на каждой карте, 2×24 ГБ не превращаются автоматически в единый пул 48 ГБ.

Небольшой SFT cold start учит полезным правкам и JSON-контракту. Он необязателен для instruct-модели, но помогает избежать GRPO-групп, где все ответы невалидны и advantage равен нулю:

```bash
WSE_CONFIG=configs/qwen35_4b_meta_lora_2x3090.json bash scripts/train_3090.sh --stage sft --max-steps 100 --output-dir runs/qwen-sft
WSE_CONFIG=configs/qwen35_4b_meta_lora_2x3090.json bash scripts/train_3090.sh --adapter runs/qwen-sft --output-dir runs/qwen-grpo
```

Или сразу GRPO:

```bash
WSE_CONFIG=configs/qwen35_4b_meta_lora_2x3090.json bash scripts/train_3090.sh --output-dir runs/qwen-grpo
```

QLoRA NF4 + визуальные наблюдения:

```bash
WSE_CONFIG=configs/qwen35_4b_meta_qlora_vlm_2x3090.json \
  bash scripts/train_3090.sh --stage sft --max-steps 100 --output-dir runs/qwen-vlm-sft
WSE_CONFIG=configs/qwen35_4b_meta_qlora_vlm_2x3090.json \
  bash scripts/train_3090.sh --adapter runs/qwen-vlm-sft --output-dir runs/qwen-vlm-grpo
```

JSON-конфиги можно менять: `model`, `lora_rank`, `lora_alpha`, `qlora`, `visual_observations`, `num_generations`, `max_completion_length`. Для текстового QLoRA достаточно включить `qlora` в LoRA-конфиге. Для BF16 VLM — выключить `qlora` в VLM-конфиге. `--resume runs/.../checkpoint-N` восстанавливает состояние trainer, а `--adapter` начинает новый этап с весами адаптера.

Конфиги рассчитаны как консервативная стартовая точка: microbatch 1 на GPU, gradient accumulation 4, группа 4, checkpointing, SDPA, короткий completion 256, без отдельной reference-копии базовой модели при PEFT. KL-reference получается отключением адаптера; после SFT это reference к исходной базе, а не к SFT-policy. Память и скорость Qwen-4B на 3090 здесь **не измерены**. При OOM сначала включить QLoRA, затем уменьшить prompt/картинку; для группы 2 уменьшить и accumulation до 2. QLoRA экономит память, но не обязана быть быстрее BF16 LoRA.

Для ускорения Gated DeltaNet можно отдельно установить совместимые [FLA](https://github.com/fla-org/flash-linear-attention) и [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d). Без них Transformers использует PyTorch fallback. Проверять совместимость с установленными PyTorch/CUDA; не включать FP8 или FlashAttention-3 на 3090.

## Что именно учится

Каждый prompt содержит описание цели, точные shapes / flatten layout / активации policy, текущие веса, публичные параметры задачи, score и выходы policy на девяти диагностических входах. VLM дополнительно получает одну RGB-картинку 256×256 с четырьмя кадрами поведения. Маленькая policy по-прежнему получает числовое состояние; pixel-input CNN и внешние Atari/MuJoCo здесь пока не реализованы.

Ответ модели — данные, не Python-код:

```json
{"updates":[{"index":0,"delta":-0.25},{"index":2,"delta":-0.1}]}
```

Индексы уникальны, `abs(delta) <= 0.25`, веса ограничены `[-4,4]`. Один ответ — одна оценка кандидата, независимо от числа исправленных весов. Пустой список — no-op. Допускается законченный `<think>...</think>` перед финальным JSON; по умолчанию thinking выключен для коротких ответов. Невалидные JSON/индексы/NaN/дубликаты отвергаются.

GRPO семплирует 4 ответа **из одного и того же состояния**. Каждая правка оценивается независимо на идентичных initial states; альтернативы не меняют состояние друг друга. Reward валидного ответа:

```text
10 * (score_after - score_before - 0.001 * mean(actual_weight_delta**2))
```

Невалидный ответ получает -11, ниже любого допустимого изменения score. Отдельной награды за JSON нет: иначе можно научиться только формату. Group-relative advantage, token masks, clipping и KL считает официальный TRL. Слишком длинные незавершённые completions маскируются. Следить за `frac_reward_zero_std`, `completions/clipped_ratio`, средним reward и private-eval; все одинаково плохие ответы не дают сигнала.

**Граница текущего алгоритма:** train — contextual, одношаговый GRPO на начальных и воспроизводимых случайно повреждённых промежуточных policies. Начальные задачи генерируются процедурно, completions семплируются online. Многошаговое взаимодействие с feedback уже доступно при inference/evaluation. Полный on-policy multi-turn GRPO с credit assignment по всей траектории пока не реализован; это следующий алгоритмический этап, а не скрытая возможность этого trainer.

## Внутренние задачи

- `bandit`: policy должна выдавать `tanh(A @ context)` для новой матрицы A; описание содержит целевую функцию. Это простой sanity check перевода спецификации в веса.
- `reach`: привести относительную 2D-позицию к нулю, управляя ускорением и гася скорость; gain/drag случайны.
- `stabilize`: удержать систему с неустойчивой пружиной около нуля; gain/drag/spring случайны.

Единая policy — `4 → 2, tanh` (10 параметров) либо `4 → hidden → 2, tanh` (`7*hidden+2` параметров). Для проверки переноса поставить `env.hidden=16` (114 параметров) и при необходимости увеличить token budget; SFT teacher поддерживает hidden >= 4. Большие сети требуют блочных/low-rank правок и выбора участков весов, а не печати всего checkpoint в prompt.

Все задачи и rollouts считаются тензорами PyTorch под `no_grad`; циклов по trajectories и объектов Gym на каждый inner rollout нет. Один цикл по физическому времени остаётся. Для маленьких policies CPU обычно уместнее: GPU заняты генерацией и LoRA, CPU считает reward. Общие random probes уменьшают шум разности score. Это простые учебные задачи, не воспроизведение количественных результатов исходного поста и не доказательство переноса на новые архитектуры.

## Оценка LLM / VLM

```bash
wse-rollout --config configs/qwen35_4b_meta_lora_2x3090.json \
  --adapter runs/qwen-grpo --episodes 96 --output-dir runs/qwen-eval
```

На новых task seeds редактор делает `edit_budget` последовательных правок (12 в meta-конфигах), каждый раз видя обновлённые веса и feedback. Невалидный ответ расходует ход как no-op. Финальные policies оцениваются на **новых private initial states**, которые не появляются в prompt или reward. Их сохраняем в `inner_policies.pt`, ответы и результаты — в `episodes.jsonl`. Для честного baseline запустить тот же command без `--adapter` с другим output-dir: получится исходный Qwen на тех же seeds. Для VLM использовать meta QLoRA VLM config. Не выбирать лучший checkpoint по private-test: для selection использовать `--split validation`.

## Быстрая проверка без скачивания моделей

```bash
python examples/smoke_grpo.py
wse-grpo --config runs/smoke/config.json --stage sft --max-steps 2 --output-dir runs/smoke/sft
python -m torch.distributed.run --standalone --nproc_per_node=2 \
  -m weight_space_env.grpo --config runs/smoke/config.json --output-dir runs/smoke/ddp
```

Smoke создаёт tiny random GPT-2 и tokenizer локально, запускает реальный PEFT + TRL и сохраняет адаптер. Это проверка интеграции, не качества: случайная LM обычно генерирует невалидный JSON, даёт одинаковые rewards и нулевой GRPO-gradient. SFT-проверка даёт ненулевой gradient. Тесты отдельно проверяют полезные/пустые/невалидные правки, независимость GRPO-кандидатов и настоящий backward уменьшенной Qwen3.5 с текстом **и image patches**. Двухпроцессный CPU GRPO также проверен; CUDA/QLoRA и 4B training требуют пользовательских GPU.

## API и числовой baseline

```python
from weight_space_env import EnvConfig
from weight_space_env.session import EditingSession

session = EditingSession(EnvConfig(tasks=("reach",), seed=7))
prompt_payload = session.snapshot()
feedback = session.edit({"updates": [{"index": 0, "delta": -0.25}]})
```

`WeightSpaceBatch` — быстрый batched tensor API; `gym.make("WeightSpace-v0")` — стандартный single-env adapter. Исчерпание edit budget — terminal state, так как бюджет часть задачи; bootstrap за пределы бюджета отсутствует. `info.evaluations` считает rollout-оценки (reset + edits), диагностические forward probes считаются отдельно от этого контракта. `inner_transitions` — число логических transitions; при смешанных задачах batched kernel может считать лишние masked rows. Rendering воспроизводит те же публичные trajectories и добавляет вычисления, не новые stochastic samples.

Числовой PPO-редактор оставлен как дешёвый baseline проверки обучаемости reward; основная обучаемая модель проекта — LLM/VLM:

```bash
wse-train --updates 300 --output runs/mixed
wse-evaluate runs/mixed/editor.pt --output runs/mixed/heldout.json
wse-benchmark --num-envs 256
```

На локальном CPU (PyTorch 2.7.0, 1 thread, 256 задач) измерено примерно 68 тыс. outer edits/s для env без LM. Это не скорость GRPO/генерации. Числовой PPO за 300 updates улучшил private scores на 128 новых задачах каждого семейства: bandit 0.416→0.983, reach 0.217→0.910, stabilize 0.004→0.827. Это результаты **MLP baseline**, не Qwen; один training seed, без оценки разброса между training runs.

## Почему LoRA / QLoRA

[LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) исследует условия, при которых LoRA сравнивается с full fine-tuning. В их RL-экспериментах на math-reasoning небольшой rank оказался достаточным; SFT при больших данных и крупных batch может проигрывать. Мы используем этот результат как основание для стартового выбора, не как гарантию на weight editing. Rank 16, alpha 32, dropout 0 и адаптация attention + MLP — проверяемая отправная точка; сравнивать rank 8/16/32 при одинаковом rollout budget и подобрать LR, например 5e-6/1e-5/2e-5.

[QLoRA](https://arxiv.org/abs/2305.14314) обучает LoRA поверх замороженной 4-bit базы. Здесь используется NF4, double quantization и BF16 computation по [документации PEFT](https://huggingface.co/docs/peft/developer_guides/quantization). Это в первую очередь экономия VRAM; статья не доказывает равенство full fine-tuning именно для нашего GRPO/VLM-env. DoRA/rsLoRA/LoRA+ не включены по умолчанию: добавлять их стоит после одинаково измеренных LoRA/QLoRA baselines, чтобы не смешивать архитектуру env и варианты параметризации.

[Qwen3.5-4B model card](https://huggingface.co/Qwen/Qwen3.5-4B) описывает единую VLM с hybrid attention/DeltaNet. Regex target-модулей проверен на этой архитектуре; attention-only список от обычного Qwen пропустил бы DeltaNet. [TRL GRPO 0.27.2](https://huggingface.co/docs/trl/v0.27.2/grpo_trainer) отвечает за сам RL-update.

### Сбалансированная оценка широкого meta-env

Каждый `wse-meta trial` теперь дополнительно сохраняет `scorecard.json`.
Для каждого split отдельно он усредняет эпизоды внутри curriculum cell,
затем cells внутри семейства, затем семейства с равными весами.
Так увеличение числа лёгких эпизодов не повышает их вес в общей оценке.
`family_means`, `min_family_mean` и `max_family_mean` показывают разброс;
для cost и retention penalty меньшие значения лучше.
Отчёт отмечает отсутствующие семейства и cells, а также число случаев и
семейств, для которых доступна каждая метрика. Неполное покрытие не
подменяется нулями: macro_mean относится только к наблюдавшимся семействам.
Для полного покрытия используйте `--cells` с curriculum-конфигом.

`wse-meta compare reference=.../episodes.jsonl candidate=.../episodes.jsonl`
добавляет `balanced.by_split`: сбалансированные парные разности
candidate − reference, после проверки одинаковых задач, бюджетов и reward.
Положительная разность score означает улучшение; положительная разность cost —
увеличение затрат. Существующий `all` остаётся средним по эпизодам.
Доверительный интервал из `all` не относится к macro_mean.

Для проверки роли памяти повторяйте один и тот же eval с теми же seeds,
числом cases и splits, добавив `--memory-mode none`; для проверки роли
обратной связи — `--feedback-mode frozen`. Сравнивайте каждый такой запуск
с исходным через `compare`. Это измеряет эффект абляции на выбранных задачах,
но само по себе не доказывает перенос на новые семейства или эффективность
обученной Qwen: для этого нужны отдельные эксперименты с адаптером.

### Потоковая память: 25 семейств, 5 backend’ов

Новый `stream_memory` добавляет три семейства:

- `delayed_recall`: воспроизведение произвольных фактов после исчезновения исходных событий;
- `fact_revision`: обновления приходят не по порядку; нужно сохранить значение с максимальной ревизией;
- `scoped_recall`: одинаковые имена обозначают разные факты в разных scope.

Агент видит только текущее событие. `advance` убирает его из следующих
наблюдений. Явное хранилище управляется действиями `put/get/delete`, ограничено
числом записей и суммой длин ключей, значений и ревизий. В директории видны ключи
и ревизии, но значения доступны только после `get`, на один следующий ход.
История действий не содержит старые значения. По завершении потока появляются
запросы; `answer` фиксирует ответ без раскрытия его правильности. Оценка
вычисляется только после всех попыток. Неотвеченные запросы считаются ошибками.
Хранилище сбрасывается между попытками; отдельно настроенная текстовая память
trial сохраняет прежнюю семантику.

Это контролируемая задача управления памятью, не произвольная файловая система,
не воспроизведение CAMP-II и не реализация Stage-Decoupled GRPO из Uni-Mem.
Здесь используется существующий trajectory-level GRPO/CISPO с терминальной
наградой. Публичный teacher читает только наблюдения и использует явное хранилище;
его успешность не означает, что обученная LLM уже освоила эту стратегию.

Конфиги:

- `configs/qwen35_4b_stream_memory_lora_2x3090.json`: 3 семейства, 9 curriculum cells,
  одна попытка, нулевая дополнительная текстовая память и история, CPU-среда,
  контроллер LoRA на двух GPU через DDP. SFT и RL используют разные начальные seeds.
- `configs/qwen35_4b_broad_memory_meta_lora_2x3090.json`: смесь 21 семейства без LLM-student;
- `configs/qwen35_4b_full_memory_meta_qlora_2x3090.json`: смесь всех 25 семейств,
  53 curriculum cells, QLoRA-контроллер на GPU0 и student на GPU1.

В смешанных конфигах текстовая память разрешена: это дополнительный канал.
Для изолированного исследования явной памяти используйте первый конфиг.
Режим `--storage-mode disabled` отключает только явное хранилище этого backend,
сохраняя задачи, seeds и бюджеты для парного сравнения. `--memory-mode none`
отдельно отключает текстовую память trial и не заменяет эту абляцию.

Проверка без GPU:

```bash
.venv/bin/python -m weight_space_env.meta.cli trial \
  --config configs/qwen35_4b_stream_memory_lora_2x3090.json \
  --baseline multitask_baseline --cells --cases 4 --splits test_id test_ood \
  --output-dir runs/memory-enabled
.venv/bin/python -m weight_space_env.meta.cli trial \
  --config configs/qwen35_4b_stream_memory_lora_2x3090.json \
  --baseline multitask_baseline --storage-mode disabled \
  --cells --cases 4 --splits test_id test_ood --output-dir runs/memory-disabled
.venv/bin/python -m weight_space_env.meta.cli compare \
  disabled=runs/memory-disabled/episodes.jsonl enabled=runs/memory-enabled/episodes.jsonl \
  --output runs/memory-comparison.json
```

Обучение контроллера (скорость и VRAM Qwen на 3090 пока не измерены):

```bash
source .venv/bin/activate
WSE_CONFIG=configs/qwen35_4b_stream_memory_lora_2x3090.json \
  bash scripts/train_3090.sh --stage sft --max-steps 100 --output-dir runs/memory-sft
WSE_CONFIG=configs/qwen35_4b_stream_memory_lora_2x3090.json \
  bash scripts/train_3090.sh --adapter runs/memory-sft --output-dir runs/memory-grpo
```

Для полного конфига с LLM-student используйте `scripts/train_student_3090.sh`
(один процесс контроллера), а не двухпроцессный DDP-скрипт.
Исследовательские источники: [Uni-Mem](https://arxiv.org/abs/2610.29671),
[CAMP-II](https://arxiv.org/abs/2611.14009). Следующий отдельный эксперимент —
разделить обучение записи и использования памяти с контролируемыми rollout-группами;
текущая реализация не приписывает обычному GRPO такую способность автоматически.

### Адаптация процесса решения: `harness`

Backend `harness` использует ту же маленькую causal LM и четыре текстовых
семейства (`knowledge/rewrite/classification/extraction`), но оставляет её веса
фиксированными. Контроллер через `configure` задаёт ограниченный JSON-рецепт:
инструкцию до 512 символов, режим source/examples/source_examples/none, индексы
публичных примеров и стратегию direct/revise. В revise student сначала генерирует
черновик, затем получает исходный вопрос и свой черновик с просьбой проверить и
исправить ответ. Это самопроверка, не проверка независимым oracle; гарантии
улучшения нет. Произвольный код не исполняется.

`evaluate` расходует отдельный бюджет публичных проверок. Настройка рецепта сама
по себе не вызывает student. `feedback_recipe` указывает, какой рецепт был оценён;
новый рецепт не получает старые метрики как будто они актуальны. `reset` возвращает
исходный рецепт без возврата потраченных ресурсов. Клоны делят один StudentEngine,
но имеют независимые состояния. Тренировка LoRA student в этом backend отсутствует.

Награда по умолчанию основана на изменении answer/content likelihood на скрытых
данных. `--exact-match` дополнительно включает реальные ответы и exact match;
при обычном reward_mode он является метрикой, а не автоматически всей наградой.
Для проверки реального выигрыша решения задач обязательно смотрите exact match.
Вызовы публичной оценки оплачиваются по solver_call_cost. Финальный рецепт
дополнительно оплачивает нормированную стоимость исполнения одного вопроса:
один вызов для direct, два для revise. Private evaluation и первоначальная
калибровка логируются отдельно и не списываются из бюджета публичных экспериментов.
Ошибки длины скрытого deployment-запроса дают нулевой score, а не раскрывают
параметры скрытых данных через валидацию действия.

`multitask_baseline` здесь — фиксированный source-context recipe. SFT teacher
перебирает source, examples и source+revise в пределах бюджета, выбирая рецепт по
публичному feedback и стоимости вызова. Это ограниченный алгоритмический teacher,
не доказательство эффективности обученного контроллера.

```bash
source .venv/bin/activate
WSE_CONFIG=configs/qwen35_4b_harness_meta_2x3090.json \
  bash scripts/train_student_3090.sh --stage sft --max-steps 100 --output-dir runs/harness-sft
WSE_CONFIG=configs/qwen35_4b_harness_meta_2x3090.json \
  bash scripts/train_student_3090.sh --adapter runs/harness-sft --output-dir runs/harness-grpo
python -m weight_space_env.meta.cli trial \
  --config configs/qwen35_4b_harness_meta_2x3090.json --adapter runs/harness-grpo \
  --cells --cases 4 --splits test_id test_ood --exact-match --output-dir runs/harness-eval
```

Конфиг резервирует GPU0 под контроллер и GPU1 под student; нужен однопроцессный
скрипт, не DDP. Скорость и VRAM на 3090 пока не измерены. Backend также можно
подключить к смеси через `harness/knowledge` и другие квалифицированные имена.
Каталог содержит 29 комбинаций backend/семейство (6 backend’ов): четыре новые
комбинации повторно используют существующие текстовые задачи с новым механизмом
адаптации, это не четыре новых набора данных.

Идея мотивирована [Harness Learning](https://arxiv.org/abs/2609.35738).
Текущий backend ограничивает процесс двумя стратегиями и не воспроизводит
программируемые harnesses статьи или совместное RL обеих моделей из JoMoHa.

### Совместная адаптация рецепта и весов student

`configs/qwen35_4b_joint_harness_meta_2x3090.json` включает в том же `harness`
действие `train`. Контроллер теперь выбирает между настройкой инструкции/контекста,
LoRA-обновлением и дополнительным вызовом проверки. Старый frozen-конфиг не меняется.
Обучение student использует только публичные support-примеры с текущим контекстом;
черновики и скрытые ответы не становятся обучающими метками. Ограничены градиентные
шаги, число обучающих примеров и токены. Стоимость включает действия, шаги,
обучающие токены и solver-вызовы.

После `train` автоматической оценки нет: `student_state_version` меняется,
`feedback_state_version` остаётся прежним до `evaluate`. Неудачное обновление
сохраняет предыдущие веса, но расходует зарезервированный вычислительный бюджет.
`reset` возвращает исходные веса и рецепт, сохраняя расходы. Исходный скрытый score
всегда считается на начальных весах, даже если первым действием был train.
Retention-пробы оцениваются только в конце и учитываются в награде нового конфига.

Для парного сравнения есть четыре режима `--adaptation-mode`:
`both`, `harness_only`, `weights_only`, `neither`. Это ограничения действий
внутри тех же задач и бюджетов; идентификатор задачи не меняется. Они применяются
к harness-эпизодам, в том числе внутри смеси. Запрещённые действия исключены из
контракта и отклоняются при исполнении. Эти абляции оценивают отключение возможностей
у одной политики, а не заменяют обучение четырёх отдельных политик.

Фиксированный baseline `harness_joint` подключает source (если разрешено), делает
один LoRA-шаг (если разрешено), оценивает результат и останавливается.
`harness_source` оставляет веса без изменений. Они нужны для сравнения с обученным
контроллером; их выигрыш не гарантирован. SFT teacher использует публичную оценку
до/после обновления и при ухудшении демонстрирует сброс с восстановлением рецепта.

```bash
source .venv/bin/activate
WSE_CONFIG=configs/qwen35_4b_joint_harness_meta_2x3090.json \
  bash scripts/train_student_3090.sh --stage sft --max-steps 100 --output-dir runs/joint-harness-sft
WSE_CONFIG=configs/qwen35_4b_joint_harness_meta_2x3090.json \
  bash scripts/train_student_3090.sh --adapter runs/joint-harness-sft --output-dir runs/joint-harness-grpo

for mode in both harness_only weights_only neither; do
  python -m weight_space_env.meta.cli trial \
    --config configs/qwen35_4b_joint_harness_meta_2x3090.json \
    --adapter runs/joint-harness-grpo --adaptation-mode "$mode" \
    --cells --cases 4 --splits test_id test_ood --exact-match \
    --output-dir "runs/joint-harness-$mode"
done
```

Сравнивайте `episodes.jsonl` через `wse-meta compare` при одинаковых seeds/cells.
Это обучение контроллера выбору процесса и supervised LoRA-адаптации student,
не совместное RL двух политик из JoMoHa. Замеры GPU и перенос обученной Qwen
на новые задачи пока не выполнены.

### Checkpoints внутри meta-эпизода

`configs/qwen35_4b_checkpoint_harness_meta_2x3090.json` расширяет совместную
адаптацию действиями `checkpoint`, `restore`, `delete_checkpoint` с целочисленным
`slot`. Сохраняются CPU LoRA-тензоры, состояние оптимизатора, рецепт и связанная
с ними публичная оценка. Базовая модель не копируется. По умолчанию доступны
2 слота и 256 MiB суммарных тензоров на эпизод; это лимит тензоров checkpoints,
а не всей памяти процесса. Число одновременно собранных RL-траекторий также
влияет на потребление RAM.

`restore` возвращает рабочее состояние, но не действия, градиентные шаги,
обучающие токены, бюджет оценок или потраченную стоимость. Каждый save/restore
расходует обычное действие. При превышении лимита старый слот остаётся целым.
Замена слота учитывает только новый размер вместо старого. Слоты независимы
между клонами и сбрасываются между попытками. Checkpoint нельзя восстановить
в другом режиме adaptation_mode.

В наблюдениях видны только занятые слоты и их общий размер: скрытые веса,
состояния оптимизатора и дополнительные сохранённые метрики туда не выдаются.
При восстановлении устаревшей оценки `feedback_state_version` остаётся -1,
и агент должен запросить `evaluate`. Восстановление актуальной оценки не
повторяет вычисления. SFT teacher сохраняет состояние перед пробным обучением
и при ухудшении публичного результата демонстрирует restore.

Обучение запускается как для joint-конфига через `train_student_3090.sh`.
Для оценки роли отката используйте один adapter с одинаковыми задачами:

```bash
python -m weight_space_env.meta.cli trial \
  --config configs/qwen35_4b_checkpoint_harness_meta_2x3090.json \
  --adapter runs/checkpoint-harness-meta/grpo --checkpoint-mode enabled \
  --cells --cases 4 --splits test_id test_ood --output-dir runs/checkpoints-on
python -m weight_space_env.meta.cli trial \
  --config configs/qwen35_4b_checkpoint_harness_meta_2x3090.json \
  --adapter runs/checkpoint-harness-meta/grpo --checkpoint-mode disabled \
  --cells --cases 4 --splits test_id test_ood --output-dir runs/checkpoints-off
python -m weight_space_env.meta.cli compare \
  off=runs/checkpoints-off/episodes.jsonl on=runs/checkpoints-on/episodes.jsonl \
  --output runs/checkpoint-comparison.json
```

Это даёт среде возможность обучать выбор экспериментов и возврат к удачной
настройке. Само наличие checkpoints не доказывает, что LLM научилась полезно
их применять. Новый revision backend’а намеренно инвалидирует старые SFT-кэши
и несовместимые resume-состояния.

### Единый прогон абляций

`trial --ablation-suite` загружает контроллер один раз и запускает reference,
затем применимые отключения возможностей с теми же seeds, splits, families и
curriculum cells. Новая policy создаётся для каждого trial; адаптация student
не переносится между вариантами. Поддержаны `no_text_memory`, `frozen_feedback`,
`no_storage`, `no_memory_channels`, `no_checkpoints`, `harness_only`, `weights_only`,
`no_adaptation`. Уже отключённые возможности не включаются обратно.

```bash
python -m weight_space_env.meta.cli trial \
  --config configs/qwen35_4b_checkpoint_harness_meta_2x3090.json \
  --adapter runs/checkpoint-harness-meta/grpo --ablation-suite \
  --ablations no_checkpoints harness_only weights_only no_adaptation \
  --cells --cases 4 --splits test_id test_ood --exact-match \
  --output-dir runs/checkpoint-harness-suite
```

Без `--ablations` выполняются все применимые варианты. Это умножает объём
оценки на число вариантов плюс reference; `--cases` с `--cells` означает число
задач на каждую cell и split. Для дешёвой проверки используйте stream_memory
конфиг с `--baseline multitask_baseline`.

В каждой подпапке находятся `episodes.jsonl`, `summary.json`, `scorecard.json`.
`suite.json` содержит протокол, настройки, завершённые варианты и парные сравнения:
разность всегда **reference − ablated**. Положительный score означает пользу
включённой возможности; положительный cost — дополнительные затраты. Результаты
балансируются по cells и семействам отдельно для каждого split. В смеси для
backend-специфичных абляций дополнительно считается `affected_backend`, чтобы
незатронутые задачи не разбавляли эффект. Нулевое покрытие отмечается явно.

При ошибке suite получает status=failed и имя незавершённого варианта;
результаты завершённых вариантов остаются доступны. Автоматического resume нет.
Отчёт обновляется атомарно; используйте отдельный output-dir для нового эксперимента.
Это абляции одной фиксированной политики, а не сравнение независимо обученных
моделей. Frozen feedback скрывает агрегированные метрики, но не ответы probe.
Suite не выбирает checkpoints по test-результатам и не меняет curriculum обучения.

### Экспорт результата адаптации и применение вне env

Команда `adapt` выполняет **одну** попытку адаптации harness по публичным
наблюдениям и экспортирует её конечное состояние. Число attempts из trial-конфига
здесь намеренно не используется. Скрытые query/retention-оценки не запускаются,
лучший результат по скрытым данным не выбирается. Для сравнения качества
по-прежнему используйте `trial`.

```bash
python -m weight_space_env.meta.cli adapt \
  --config configs/qwen35_4b_checkpoint_harness_meta_2x3090.json \
  --adapter runs/checkpoint-harness-meta/grpo --family knowledge --seed 1000000 \
  --output-dir runs/adapted-student-001
python -m weight_space_env.meta.cli deploy \
  --artifact runs/adapted-student-001 --question 'What is the code of item_123?'
```

Вопрос должен относиться к документу или правилу конкретной задачи; пример выше
показывает только синтаксис. Для собственных задач используйте существующий
`backend_options.tasks_path` с JSONL и нужными split/family. Вместо обученного
контроллера `adapt` также принимает `--baseline harness_source` или `harness_joint`.
Baseline служит проверкой рабочего процесса и не является обученным meta-агентом.

Артефакт состоит из `adapter.safetensors` и `artifact.json`: веса LoRA, параметры
базовой модели, её fingerprint, собранный inference-контекст и стратегия
`direct/revise`. Полный dataset, скрытые query, retention, feedback-примеры и
оптимизатор не экспортируются. В контексте остаются выбранные публичные source
и support-примеры, поскольку они нужны для ответа. Это inference-артефакт,
а не checkpoint для продолжения обучения.

`deploy` загружает только student и не создаёт environment или контроллер.
Используется тот же алгоритм сборки второго вопроса для revise, что и в env.
Возвращаются ответ и число solver-вызовов/токенов. При необходимости устройство
можно изменить через `--device cpu` или `--device cuda:0`; dtype/квантизация
остаются свойствами исходного student. Базовая модель должна быть доступна по
сохранённому имени/пути, её веса в артефакт не включены. Проверяются fingerprint,
checksum файла адаптера, ключи, формы, dtype и конечность тензоров.

Существующий каталог назначения не перезаписывается; запись идёт через временный
каталог с последующим rename. Совпадение ответов до и после экспорта проверено на
маленькой локальной модели, включая настоящий LoRA-шаг. Это проверка сохранения
поведения, а не доказательство качества адаптации Qwen.

### Перенос на полностью исключённые семейства

ID/OOD разделяет примеры и условия внутри семейств. Новый протокол `transfer`
дополнительно исключает целые группы задач из **нашего post-training**:

```bash
python -m weight_space_env.meta.cli transfer \
  --config configs/qwen35_4b_checkpoint_harness_meta_2x3090.json \
  --holdout extraction --output-dir runs/extraction-transfer-configs
```

Генерируются `train.json`, `validation_seen.json`, `test_unseen.json`.
Curriculum фильтруется по разделению; неактивные backend’ы удаляются из смеси.
Прежние pilot_path и sft_cache снимаются, чтобы новый эксперимент не использовал
калибровку/демонстрации из исходного полного распределения. Начинайте SFT с base
модели, затем передавайте только адаптеры этого transfer-эксперимента.

В смесях общий генератор text-задач считается одной группой: исключение
`harness/knowledge` автоматически исключает и `llm_student/knowledge`, если
он присутствует. Квалифицированные имена нужны только для mixture-конфига.
Для произвольных внешних datasets семантические дубли между разными названиями
семейств автоматически не обнаруживаются — разбиение данных нужно проверять отдельно.

Готовый пример находится в `configs/transfer_harness_extraction/`: обучение на
knowledge/rewrite/classification, тест на extraction. Пример запуска:

```bash
WSE_CONFIG=configs/transfer_harness_extraction/train.json \
  bash scripts/train_student_3090.sh --stage sft --max-steps 100 --output-dir runs/transfer-sft
WSE_CONFIG=configs/transfer_harness_extraction/train.json \
  bash scripts/train_student_3090.sh --adapter runs/transfer-sft --output-dir runs/transfer-grpo
python -m weight_space_env.meta.cli trial \
  --config configs/transfer_harness_extraction/validation_seen.json \
  --adapter runs/transfer-grpo --cells --cases 4 --splits validation \
  --output-dir runs/transfer-validation
python -m weight_space_env.meta.cli trial \
  --config configs/transfer_harness_extraction/test_unseen.json \
  --adapter runs/transfer-grpo --cells --cases 4 --splits test_id test_ood \
  --exact-match --ablation-suite --ablations no_adaptation weights_only harness_only \
  --output-dir runs/transfer-heldout
```

Выбирайте checkpoints по validation_seen; test_unseen используйте для итогового
измерения. Основные training entry points отвергают evaluation-конфиги и
семейства/curriculum вне заявленного разделения. При загрузке адаптера проверяется
его `experiment.json`: неизвестное или другое transfer-происхождение отклоняется.
Это проверка записанной конфигурации, не криптографическое доказательство истории
обучения. Она не устанавливает, какие задачи модель видела при исходном pretraining.

`trial` записывает transfer-протокол в отчёт; suite сохраняет его в описании
политики. На test_unseen разрешены test_id/test_ood, на validation_seen необходимо
явно указать `--splits validation`. Не смешивайте результаты разных разбиений:
один удачный holdout не доказывает универсальный перенос. Рекомендуется повторить
эксперимент с другими исключёнными семействами и несколькими seeds обучения.

### Батчирование оценки harness и микробенчмарк

Прямой (`direct`) harness теперь оценивает likelihood нескольких примеров одним
батчем, используя `backend_options.student.batch_size`. Раньше harness передавал
примеры в StudentEngine по одному, даже когда у student был настроен больший batch.
Проверка длины изолирует неподходящие примеры до выполнения батча: они получают
прежнюю неудачную оценку, остальные продолжают обрабатываться.

Число логических solver-вызовов и их стоимость не уменьшаются от батчирования:
семантика бюджета остаётся на уровне вопросов. Ускоряется выполнение вычислений.
Этот первый замер относится только к прямой likelihood-оценке. Батчирование
генерации и revise описано отдельно ниже; общий RL-пайплайн не замерялся.

```bash
python examples/benchmark_harness.py \
  --config configs/qwen35_4b_checkpoint_harness_meta_2x3090.json \
  --family knowledge --rows 24 --batch-size 4 --repeats 5
```

Скрипт использует повторённые публичные feedback-примеры, прогревает оба пути,
чередует порядок измерений и синхронизирует CUDA перед/после таймера. Он выводит
медианы времени и расхождение метрик. На локальной крошечной float32 CPU-модели:
24 примера, batch=4, пять повторов — примерно 22.9 ms поштучно против 7.4 ms
батчем (3.1×), максимальное расхождение метрик около 8.7e-19 в этом запуске.
Это не замер Qwen/3090 и не оценка ускорения всего обучения. Больший batch требует
больше памяти; фактический размер выбирайте по своему student и длине контекста.


### Батчевая генерация student

`StudentEngine.generate_many` обрабатывает независимые запросы с левым padding,
attention mask и отдельным учётом EOS для каждой строки. Порядок ответов совпадает
с порядком вопросов. `generation_batch_size` в настройках student управляет
размером генерационного батча; по умолчанию используется `batch_size`. Размер
генерационного KV-cache растёт с batch и длиной последовательности.

Exact-match оценка теперь вызывает generate_many. В harness-стратегии revise
сначала батчем генерируются независимые черновики, затем батчем оцениваются
запросы на исправление; при exact-match ответы исправляющего прохода также
генерируются батчами. Это не меняет количество логических solver-вызовов или
их стоимость. Токены padding после первого EOS не входят в completion_tokens.

```bash
python examples/benchmark_harness.py \
  --config configs/qwen35_4b_checkpoint_harness_meta_2x3090.json \
  --mode generation --rows 24 --batch-size 4 --repeats 5
```

На крошечной float32 CPU-модели с короткими ответами этот замер дал 55.9 ms
поштучно против 15.1 ms батчем (3.7×); ответы и учёт токенов совпали. Это не
замер GPU или полного RL-обучения. На других моделях/dtype батчирование может
изменить численные округления и выбор почти равных logits: микробенчмарк явно
выводит generation_outputs_match, не предполагая универсального совпадения.

Версии student runtime и harness обновлены. Старые fingerprint-зависимые
SFT-кэши/resume-состояния и экспортированные артефакты не считаются автоматически
совместимыми; для нового runtime нужны новые кэши и повторный экспорт артефактов.

### Последовательная адаптация без сброса student: `continual_harness`

`configs/qwen35_4b_continual_harness_meta_2x3090.json` задаёт последовательность
из трёх разных задач одного текстового семейства. Контроллер переключает задачи
действием `advance_task`. Веса LoRA и состояние оптимизатора сохраняются; расходы
на действия, градиенты, примеры, токены и публичные оценки остаются общими.
Рецепт, текущая история и checkpoint-слоты очищаются на границе задачи, чтобы
индексы примеров и контекст старой задачи не применялись к новой случайно.
Текстовая память trial при этом сохраняется. `reset` всё ещё сбрасывает student
к исходным весам, без возврата бюджета. `stop` заканчивает всю последовательность.

Только после завершения всех outer attempts считается скрытая оценка:

- начальное качество каждой задачи на исходных весах;
- качество на состоянии student, сохранённом в конце соответствующей задачи;
- качество всех задач на конечных весах student.

Итоговый reward использует среднее качество по **всем** задачам последовательности,
включая непройденные. Для каждой задачи в двух последних оценках используется
одинаковый её последний рецепт. `last_backward_transfer` — средняя разность
конечного качества и качества в момент ухода с прежних посещённых задач;
`last_mean_forgetting` — среднее положительное ухудшение по ним;
`last_task_coverage` — доля посещённых задач (не доля успешно решённых).
Если прежних посещённых задач нет, forgetting/BWT равны нулю: смотрите coverage.

Эти метрики характеризуют recipe-conditioned удержание. Source-контекст может
компенсировать потерю знаний в весах; используйте `--adaptation-mode weights_only`
для отдельного измерения параметрического удержания. Полная матрица лежит в
`episodes[].continual`, агрегаты — в scorecard и парных сравнениях.
Терминальные query и retention вычисления логируются отдельно; их объём растёт
с длиной последовательности. Для диагностики сохраняются CPU-состояния student
на границах задач, что также увеличивает RAM.

```bash
WSE_CONFIG=configs/qwen35_4b_continual_harness_meta_2x3090.json \
  bash scripts/train_student_3090.sh --stage sft --max-steps 100 --output-dir runs/continual-sft
WSE_CONFIG=configs/qwen35_4b_continual_harness_meta_2x3090.json \
  bash scripts/train_student_3090.sh --adapter runs/continual-sft --output-dir runs/continual-grpo
python -m weight_space_env.meta.cli trial \
  --config configs/qwen35_4b_continual_harness_meta_2x3090.json \
  --adapter runs/continual-grpo --ablation-suite \
  --ablations weights_only harness_only no_adaptation \
  --cells --cases 4 --splits test_id test_ood --output-dir runs/continual-eval
```

Публичный SFT teacher распределяет действия между задачами; `multitask_baseline`
делает по одному LoRA-шагу на задачу, если хватает бюджета. Это проверочные
алгоритмы, не доказательство обучения переносимой стратегии. Внешний JSONL
должен предоставлять разные task_id для последовательности; повтор выбранного
ID явно отклоняется. `transfer` объединяет continual_harness с harness и
llm_student в одну text-группу, предотвращая исключение только одной реализации
общего генератора.

Исходный continual-конфиг использует новые экземпляры одного семейства.
Управляемый replay и смешение семейств описаны ниже. Обучение генератора задач
остаётся отдельным расширением.

### Управляемый replay в последовательной адаптации

`configs/qwen35_4b_replay_continual_meta_2x3090.json` добавляет ограниченный
буфер публичных обучающих пар с действиями:

- `remember`: сохранить текущий support-пример по support_id в выбранный slot;
- `forget`: освободить slot;
- `replay`: выбрать занятые slots, при желании добавить current_ids из текущего
  support и выполнить заданное число LoRA-шагов на полученной смеси.

Буфер сохраняется при advance_task и reset, но очищается между outer attempts.
Checkpoint/restore возвращает веса и рецепт, не содержимое replay-буфера.
Записывать произвольные ответы или выбирать скрытые query/feedback-примеры через
remember нельзя. В наблюдении видны только явно сохранённые публичные пары.
Сохранение ограничено числом slots и replay_tokens; токены считаются по полному
encoded обучающему примеру с prompt-template и ответом. Замена слота атомарна;
при превышении лимита прежняя запись остаётся.

Replay обучает **без source-контекста и текущей инструкции**: иначе контекст
новой задачи мог бы менять смысл старых примеров. Общие gradient_budget,
example_budget и training_token_budget расходуются так же, как при train.
Неудачное обновление не возвращает зарезервированные ресурсы. `replay_examples`
учитывает все примеры replay-батча, включая добавленные current_ids.
Публичная оценка после replay по-прежнему требует отдельного evaluate.

Проверочный teacher/baseline сохраняет по одному примеру на задачу, циклически
заменяет слоты и после текущего train повторяет до двух старых примеров вместе
с одним текущим. Это фиксированный стартовый алгоритм, не оптимальный выбор
данных. Обучаемый контроллер может выбирать другие пары, слоты и число шагов.

```bash
WSE_CONFIG=configs/qwen35_4b_replay_continual_meta_2x3090.json \
  bash scripts/train_student_3090.sh --stage sft --max-steps 100 --output-dir runs/replay-sft
WSE_CONFIG=configs/qwen35_4b_replay_continual_meta_2x3090.json \
  bash scripts/train_student_3090.sh --adapter runs/replay-sft --output-dir runs/replay-grpo
python -m weight_space_env.meta.cli trial \
  --config configs/qwen35_4b_replay_continual_meta_2x3090.json \
  --adapter runs/replay-grpo --ablation-suite --ablations no_replay \
  --cells --cases 4 --splits test_id test_ood --output-dir runs/replay-ablation
```

Отдельный запуск принимает `--replay-mode disabled`. Он исключает операции
буфера из контракта и отклоняет их при исполнении, сохраняя идентичность задач и
доступные вычислительные бюджеты. Это одинаковые лимиты, не принудительно равный
фактический расход: сопоставляйте качество, forgetting и cost вместе. Реальная
польза replay для обученного Qwen ещё требует GPU-эксперимента.


### Разные семейства внутри одной последовательности

`configs/qwen35_4b_mixed_continual_meta_2x3090.json` сохраняет student и replay
при переходах между knowledge, rewrite, classification и extraction.
`sequence_mode` задаёт порядок:

- `same` — прежнее поведение, новые экземпляры одного семейства;
- `cycle` — цикл по явному списку sequence_families, начиная с выбранного anchor;
- `shuffle` — anchor первым, затем остальные семейства в перемешанном порядке,
  воспроизводимом по seed/split; при необходимости цикл повторяется.

Для cycle/shuffle обязателен непустой список sequence_families без повторов.
Список должен содержать все семейства, выбранные как anchors в meta_env.families.
При длине последовательности, равной размеру списка, каждое семейство встречается
один раз. Если длина меньше, некоторые семейства не попадут в конкретный trial.
Seed и split определяют новые экземпляры задач, а не только порядок.

В observation виден порядок типов задач, но будущие документы, support и
ответы не раскрываются. Replay-пары помечаются семейством и индексом исходной
задачи. Терминальный отчёт содержит `continual.family_order` и `family_scores`
с исходным, промежуточным и конечным качеством по фактически вошедшим семействам.
Общий scorecard группирует **целые последовательности по первому семейству**;
для анализа результатов отдельных внутренних семейств используйте family_scores.

```bash
WSE_CONFIG=configs/qwen35_4b_mixed_continual_meta_2x3090.json \
  bash scripts/train_student_3090.sh --stage sft --max-steps 100 --output-dir runs/mixed-continual-sft
WSE_CONFIG=configs/qwen35_4b_mixed_continual_meta_2x3090.json \
  bash scripts/train_student_3090.sh --adapter runs/mixed-continual-sft --output-dir runs/mixed-continual-grpo
python -m weight_space_env.meta.cli trial \
  --config configs/qwen35_4b_mixed_continual_meta_2x3090.json \
  --adapter runs/mixed-continual-grpo --ablation-suite --ablations no_replay weights_only \
  --cells --cases 4 --splits test_id test_ood --output-dir runs/mixed-continual-eval
```

Family-transfer разбиение учитывает и внутренний список sequence_families:
исключённые text-группы удаляются из train-последовательностей, в том числе
вложенных в mixture. Если внутренний пул содержит семейство, не объявленное среди
anchors исходного transfer-конфига, генератор разбиения требует сначала явно
объявить его. Вручную добавленная held-out группа в train-пул отклоняется.
Это инфраструктура межсемейственного переноса; выигрыш обученного контроллера
и снижение забывания пока не подтверждены GPU-экспериментами.

### Неопределённость и парные сравнения

`scorecard.json` и balanced-секции ablation suite автоматически включают
`uncertainty` для каждой метрики: 95% percentile bootstrap-интервал, 2000
повторов, локальный seed 0. Ресэмплируются целые trials внутри каждой ячейки;
затем сохраняется равный вес ячеек внутри семейства и семейств внутри split.
В парных сравнениях ресэмплируется разность на одной и той же задаче, а не
независимые оценки двух политик. Повторная агрегация переставленных строк
воспроизводит результат и не меняет RNG обучения.

Если хотя бы в одной представленной ячейке метрики меньше двух trials,
`ci95=null`, `status=insufficient_cases`. Для полезной оценки нужны существенно
большие выборки; два примера — лишь минимальная техническая граница.
Интервал условен на наблюдаемых семействах и ячейках: он не оценивает перенос
на неизвестные семейства, случайность повторного обучения контроллера или
корреляцию между пользовательскими дублированными задачами. Независимые
обучающие seeds следует оценивать отдельно. Пропущенные семейства/ячейки
показаны также отдельно для каждой метрики; узкий интервал не заменяет покрытие.

`paired_case_fractions` показывает доли положительных, нулевых и отрицательных
разностей по trials (без macro-взвешивания). Знак следует полю `direction`:
в ablation suite это reference minus ablated. Положительная разность cost или
forgetting означает увеличение расхода или забывания, а не улучшение.
Это описательная оценка, без поправки на множественные сравнения; выбирать
checkpoint следует на validation, а test использовать для итоговой проверки.
Вызовы Python `scorecard` / `paired_scorecard` позволяют задать
`bootstrap_samples` (>=100) и `bootstrap_seed` (>=0).

### Обучение при разных бюджетах

`curriculum.budget_profiles` разворачивает каждую task cell в несколько
ресурсных режимов. Профиль содержит `name`, обычные `overrides`
(action_budget, gradient_budget, example_budget, label_budget) и опциональные
`resource_limits` для harness/continual_harness: evaluation_budget (0..32),
training_token_budget (>0). Размеры данных, student, reward и стоимость
операций профилем не меняются. Ограничения применяются также к дочернему
backend в mixture и видны агенту через обычные remaining budgets;
название профиля в observation не добавляется.

Готовый `configs/qwen35_4b_budget_continual_meta_2x3090.json` содержит 24 ячейки:
4 семейства × 2 сложности × 3 бюджета. SFT и interactive GRPO используют
одинаковое разворачивание. До адаптивного семплирования curriculum посещает
каждую ячейку, затем сохраняет uniform floor. Полный SFT-проход требует
как минимум 24 задач; это не обещание достаточного числа шагов обучения.

```bash
WSE_CONFIG=configs/qwen35_4b_budget_continual_meta_2x3090.json \
  bash scripts/train_student_3090.sh --stage sft --max-steps 100 --output-dir runs/budget-sft
WSE_CONFIG=configs/qwen35_4b_budget_continual_meta_2x3090.json \
  bash scripts/train_student_3090.sh --adapter runs/budget-sft --output-dir runs/budget-grpo
python -m weight_space_env.meta.cli trial \
  --config configs/qwen35_4b_budget_continual_meta_2x3090.json \
  --adapter runs/budget-grpo --cells --cases 8 --splits test_id test_ood \
  --ablation-suite --ablations no_replay weights_only --output-dir runs/budget-eval
```

Для применения профилей при CLI-оценке необходим `--cells`; без него действует
базовый бюджет meta_env. Внутри каждой исходной ячейки профили используют
одинаковые task seeds и отдельные case IDs. `budget_scorecards.json` в каждом
run показывает качество, расходы и интервалы отдельно по профилям.
Общий scorecard усредняет все ячейки, поэтому отдельные профили нужны для
анализа зависимости качества от ресурсов. Сравнение разных бюджетов не
является равнобюджетной ablation: строгий comparator по-прежнему отвергает
разные caps. Доступный бюджет не гарантирует, что политика его использует.
Улучшение обученного Qwen и производительность на 2×3090 ещё не измерены.

### Выбор обучающих примеров и устойчивость к шуму

В harness и continual_harness действие `train` принимает необязательный `ids`:
`{"op":"train","ids":[0,2],"steps":1,"lr":0.0002,"optimizer":"adamw"}`.
Это непустой список уникальных индексов текущего публичного support.
Без ids сохраняется обучение на всех примерах. Градиентные примеры и токены
списываются только за выбранные строки. Неверные индексы отклоняются до
обучения, с обычной оплатой недопустимого действия. Выбор строк не меняет
inference recipe: если нужно исключить остальные support-примеры также из
контекста, установите context_mode=none либо выберите соответствующие recipe ids.
Replay по-прежнему отдельно выбирает свои slots и current_ids.

`curriculum.noise_profiles` задаёт список `{name, support_noise}` с долей
искажённых support-ответов от 0 до 1. Профили допустимы для llm_student,
harness и continual_harness; поддерживаются также в mixture. Они сочетаются
с budget_profiles декартовым произведением. При `trial --cells` сохраняются
общие seeds исходной ячейки: source, feedback, query и retention остаются
чистыми, меняются только support-ответы. Имя профиля и истинная доля шума
не добавляются в observation. Агент может использовать публичный source
и feedback для принятия решений, но маска повреждённых ответов не раскрывается.

`noise_scorecards.json` показывает результаты отдельно по уровням шума;
при наличии бюджетных профилей внутри каждого уровня усредняются бюджеты.
Для анализа их взаимодействия используйте cells в episodes.jsonl. Это
контролируемое искажение ответов, а не модель всех видов реального шума.
Количество повреждений округляется как floor(support_size*noise+0.5).

Конфиг `configs/qwen35_4b_robust_continual_meta_2x3090.json` содержит
72 ячейки: 4 семейства × 2 сложности × 3 бюджета × 3 уровня шума.
При support_size=4 повреждается 0, 1 или 2 ответа. Команды обучения и оценки
те же, что для budget-конфига, с заменой WSE_CONFIG/--config и каталогов runs.
Шаблонный SFT teacher пока не обучает специальной стратегии фильтрации шума;
выбор ids доступен RL-агенту. Выигрыш селективного обучения нужно измерить.
Ревизия harness обновлена: старые runtime-зависимые кеши/артефакты следует
пересоздать, строгий resume через смену интерфейса не поддерживается.

Для ячеек одного семейства с совпадающим упорядоченным набором seeds
bootstrap использует согласованные выборки, сохраняя зависимость между
профилями. Добавление идентичной копии профильной ячейки поэтому не сужает
интервал. Частично пересекающиеся пользовательские наборы seeds и повторяющиеся
внешние task IDs этим механизмом не моделируются; такие выборки требуют
отдельного анализа кластеров.

### Проверка пользы выбора обучающих примеров

`trial.train_selection_mode` принимает `selected` (по умолчанию) и
`all_support`. Второй режим — явная интервенция только в действие train:
валидный ids принимается, но обучение использует весь текущий support.
Режим указан в observation и описании действия. Лимиты не увеличиваются,
примеры и токены списываются полностью; если весь support не помещается,
действие отклоняется по обычным правилам. Некорректные ids остаются ошибкой.
Режим сохраняется при advance_task/reset/clone и применяется также при adapt.
Replay и выбор контекста остаются отдельными доступными механизмами.

Для обучаемых harness/continual_harness ablation suite автоматически предлагает
`no_train_selection`; он доступен также через
`trial --train-selection-mode all_support`. Пример проверки:

```bash
python -m weight_space_env.meta.cli trial \
  --config configs/qwen35_4b_robust_continual_meta_2x3090.json \
  --adapter runs/robust-continual-meta/grpo --cells --cases 8 --splits test_id test_ood \
  --ablation-suite --ablations no_train_selection no_replay \
  --output-dir runs/robust-selection-eval
```

Сравнение использует одну политику на одинаковых задачах и доступных бюджетах;
фактический расход может различаться. Оно измеряет эффект возможности выбирать
строки в train вместе с её влиянием на расход, не изолированный эффект качества
данных при равном числе обучающих токенов. Если политика никогда не задаёт ids,
ожидается нулевая разница. Для запрета обхода через replay запускайте отдельную
suite с `--replay-mode disabled`. Это не сравнение независимо переобученных агентов.
Ревизия harness снова изменена для строгой проверки совместимости артефактов.

### SFT teacher с последовательным отбором support

`meta_env.backend_options.teacher_support_search=true` включает ограниченный
поиск в joint teacher. Он пробует три фиксированных набора: чётные индексы,
нечётные индексы и весь support. Каждый кандидат обучается на одну итерацию
от одного сохранённого состояния student, затем оценивается по публичному
feedback. Лучшее строгое улучшение сохраняется в другом слоте; в конце
восстанавливается лучший student либо исходный, если улучшения не было.
Исходный inference recipe сохраняется, отдельного поиска recipe здесь нет.

Все checkpoint/train/evaluate/restore входят в SFT-траекторию и расходуют
обычные бюджеты. Teacher не читает query, не вызывает finish и не получает
маску испорченных support-ответов. Это последовательный демонстрационный
поиск, не бесплатный скрытый перебор кандидатов. Сравнивается feedback score;
teacher не оптимизирует стоимость поиска, а несколько проверок могут привести
к переобучению на feedback. Поэтому итоговую полезность оценивайте по query
с учётом расходов, отдельно от качества демонстраций.

Нужны два свободных checkpoint-слота, включённые обучение/выбор строк,
минимум два support-примера, две доступные проверки и восемь действий.
Иначе используется прежняя joint-демонстрация. Поиск может остановиться
раньше из-за градиентного, токенного или example-бюджета. В continual без
replay применяется в пределах бюджета этапа; continual teacher с включённым
replay по-прежнему использует свою replay-стратегию.

Готовый `configs/qwen35_4b_selection_teacher_meta_2x3090.json` использует
обычный harness: 4 семейства × 2 сложности × 3 уровня шума. Это отдельный
эксперимент для освоения выбора данных, а не замена mixed-continual-конфига.

```bash
WSE_CONFIG=configs/qwen35_4b_selection_teacher_meta_2x3090.json \
  bash scripts/train_student_3090.sh --stage sft --max-steps 100 --output-dir runs/selection-sft
WSE_CONFIG=configs/qwen35_4b_selection_teacher_meta_2x3090.json \
  bash scripts/train_student_3090.sh --adapter runs/selection-sft --output-dir runs/selection-grpo
python -m weight_space_env.meta.cli trial \
  --config configs/qwen35_4b_selection_teacher_meta_2x3090.json \
  --adapter runs/selection-grpo --cells --cases 8 --splits test_id test_ood \
  --ablation-suite --ablations no_train_selection no_checkpoints \
  --output-dir runs/selection-eval
```

SFT теперь также применяет train_selection_mode; в all_support teacher не
демонстрирует выбор подмножеств. Ревизия harness обновлена для инвалидации
старых runtime-зависимых кешей. Результаты обучения Qwen ещё не измерены.
