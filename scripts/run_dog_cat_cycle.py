"""Run ten dog -> cat -> beach -> dog -> living room cycles (40 edits).

Uses the same model, initial prompt, and latent propagation as the pizza run.
Usage (as run for the supplement's replacement-cycle figure, on one L40S):
    python scripts/run_dog_cat_cycle.py --output-dir outputs/dog_cat_9b --cpu-offload
"""

import run_dog_pizza_cycle as experiment

experiment.CYCLE = (
    "Replace the dog with a cat in the same position. Keep the living room background unchanged.",
    "Change the background from the living room to a sunny beach with sand and ocean. Keep the cat unchanged.",
    "Replace the cat with a golden retriever dog in the same position. Keep the beach background unchanged.",
    "Change the background from the beach back to a cozy living room with a sofa, a coffee table, "
    "a rug, and warm natural window light. Keep the dog unchanged.",
)

if __name__ == "__main__":
    experiment.main()
