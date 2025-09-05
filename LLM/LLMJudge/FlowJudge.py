import pandas as pd

from flow_judge import Vllm, Llamafile, Hf, EvalInput, FlowJudge
from flow_judge.metrics import RESPONSE_FAITHFULNESS_5POINT


model = Llamafile()

faithfulness_judge = FlowJudge(metric=RESPONSE_FAITHFULNESS_5POINT, model=model)


def judge(query, context, response):
    eval_input = EvalInput(
        inputs=[
            {"query": query},
            {"context": context},
        ],
        output={"response": response},
    )

    result = faithfulness_judge.evaluate(eval_input, save_results=False)
    return result


if __name__ == "__main__":
    synthetic_data_file = (
        "../SyntheticDatasetGeneration/qwen_generated_synthetic_dataset.tsv"
    )
    synthetic_data = pd.read_csv(synthetic_data_file, sep="\t")
    scores = []

    for row in synthetic_data:
        prompt = f"""
            You are a data specialist developing an NLP model designed to classify user messages into one of five categories:
            {row["topic"]}
        
            Since real customer data cannot be used, your task is to generate synthetic training messages for each topic.
        
            For a given topic, create a realistic and diverse message that follows this exact format:
            Message;topic;sender;location;time
        
            — Ensure the message is semicolon-separated with exactly five fields.
            — Use language appropriate to the topic, with varied vocabulary and phrasing.
            — Avoid repeating structures or content across messages.
            — Keep the messages natural and representative of real user communication.
            - Do not add any additional information.
            """
        scores.append(judge(row, row["topic"], row["message"]))
