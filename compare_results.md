# Mutagym model comparison

7 test conversations per model, temperature 0.

| Model | Passed | Avg. time per answer |
| --- | --- | --- |
| qwen2.5:3b | 7/7 | 49.9 s |
| llama3.2:3b | 6/7 | 55.2 s |
| qwen2.5:7b | 5/7 | 83.6 s |
| llama3.1:8b | 5/7 | 141.4 s |
| phi3 | 0/7 | 0.0 s |

## Details

| Model | Test | Result | Tools called | Seconds |
| --- | --- | --- | --- | --- |
| qwen2.5:3b | complete request | pass | create_workout_plan | 78.9 |
| qwen2.5:3b | missing information | pass | - | 11.3 |
| qwen2.5:3b | other wording | pass | create_workout_plan | 79.0 |
| qwen2.5:3b | swap exercise | pass | swap_exercise | 66.7 |
| qwen2.5:3b | save plan | pass | save_plan | 40.8 |
| qwen2.5:3b | view saved plans | pass | list_saved_plans | 45.2 |
| qwen2.5:3b | memory | pass | remember_user | 27.5 |
| llama3.2:3b | complete request | pass | create_workout_plan | 77.8 |
| llama3.2:3b | missing information | FAIL | create_workout_plan | 72.5 |
| llama3.2:3b | other wording | pass | create_workout_plan | 62.5 |
| llama3.2:3b | swap exercise | pass | swap_exercise | 45.5 |
| llama3.2:3b | save plan | pass | save_plan | 49.8 |
| llama3.2:3b | view saved plans | pass | list_saved_plans | 38.9 |
| llama3.2:3b | memory | pass | remember_user | 39.5 |
| qwen2.5:7b | complete request | FAIL | - | 112.6 |
| qwen2.5:7b | missing information | pass | - | 36.2 |
| qwen2.5:7b | other wording | FAIL | - | 18.2 |
| qwen2.5:7b | swap exercise | pass | swap_exercise | 157.5 |
| qwen2.5:7b | save plan | pass | save_plan | 81.1 |
| qwen2.5:7b | view saved plans | pass | list_saved_plans | 133.5 |
| qwen2.5:7b | memory | pass | remember_user | 46.0 |
| llama3.1:8b | complete request | pass | create_workout_plan | 116.2 |
| llama3.1:8b | missing information | FAIL | create_workout_plan | 155.5 |
| llama3.1:8b | other wording | FAIL | remember_user | 30.5 |
| llama3.1:8b | swap exercise | pass | swap_exercise | 225.3 |
| llama3.1:8b | save plan | pass | save_plan | 84.5 |
| llama3.1:8b | view saved plans | pass | list_saved_plans | 207.8 |
| llama3.1:8b | memory | pass | remember_user | 170.2 |
| phi3 | complete request | FAIL | - | 0.0 |

## What each test checks

- **complete request:** calls create_workout_plan with goal, 3 days, 45 min, dumbbells
- **missing information:** asks for details instead of guessing
- **other wording:** understands strength, 4 days
- **swap exercise:** calls swap_exercise for day 1
- **save plan:** calls save_plan with the name
- **view saved plans:** calls list_saved_plans
- **memory:** calls remember_user
