# Assignment 5: From Generation to Reasoning

## Objective
Post-train the course's Practical GPT model using
REINFORCE policy gradient optimization.

## Target Format
The generated continuation must begin with "indeed"
and contain eight generated words. The reward is
5 for a correct opening and 0 otherwise.

The target word is learned through reinforcement
learning, not inserted during inference.

## Evaluation Results

| Evaluation | Base GPT | RL GPT |
|---|---:|---:|
| Development | 0% | 89% |
| Final | 0% | 77% |

The final evaluation used 10 new prompts and
100 generated responses per model.

The initial two experiments attempted to learn
both opening and closing words. Neither learned
the closing word, so the target was simplified.

## Docker Deployment

From the repository root, run:

    docker build -t sps-genai-assignment5 .
    docker run -d --name assignment5-api -p 8005:80 sps-genai-assignment5

Open http://localhost:8005/docs

## API Endpoints

- POST /generate_with_gpt
- POST /generate_with_rl

Example request: {"prompt": "my friend"}

Both endpoints were tested successfully inside
Docker and returned HTTP 200.

## Limitations

Format compliance does not measure grammatical
coherence or semantic accuracy. The lower final
evaluation score indicates imperfect generalization.
