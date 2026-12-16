"""Ask Qwen successive free-form questions about one complete raw object."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from scripts.qwen_perception_eval import (_decode, _prefill, decoder_context, generation_budget,
                                          generation_end_ids, thinking_final_start)
from scripts.qwen_perception_interface import load_adapter, render_object
from tensor_semantics.qwen import MODEL_9B, REVISIONS, chat_frame, load_qwen, model_source


DEFAULT_ADAPTER = Path(__file__).resolve().parents[1] / 'records/qwen-evidence/perception-744/gpu/fit/adapter.pt'
MARKER = '__tensor_semantics_input__'


def turn_suffix(tokenizer, before, questions, answers, *, thinking=False):
    if len(questions) != len(answers) + 1:
        raise ValueError('the next question must follow the completed dialogue')
    messages = [{'role': 'user', 'content': MARKER + '\n' + questions[0]}]
    for answer, question in zip(answers, questions[1:], strict=True):
        messages.extend(({'role': 'assistant', 'content': answer}, {'role': 'user', 'content': question}))
    native = tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=thinking, add_generation_prompt=True)
    if not native.startswith(before + MARKER):
        raise ValueError('chat template changed the placement of the raw object')
    return native[len(before + MARKER):]


def converse(lm, tokenizer, obj, questions, arm, adapter, max_tokens=None, *, thinking=True):
    import torch
    before, _ = chat_frame(tokenizer, thinking=thinking)
    embedding = lm.get_input_embeddings()
    prefix = render_object(obj, tokenizer, arm, adapter=adapter, embedding=embedding, before=before)
    eos = generation_end_ids(lm, tokenizer)
    past_questions, answers = [], []
    for question in questions:
        past_questions.append(question)
        tail = turn_suffix(tokenizer, before, past_questions, answers, thinking=thinking)
        suffix_ids = tokenizer.encode(tail, add_special_tokens=False)
        budget = generation_budget(lm, len(prefix) + len(suffix_ids), max_tokens)
        torch.cuda.synchronize(embedding.weight.device)
        started = perf_counter()
        state = _prefill(lm, prefix, suffix_ids, use_cache=True)
        generated = _decode(lm, state, [[]], budget, eos, sample=thinking)[0]
        del state
        torch.cuda.synchronize(embedding.weight.device)
        visible = generated
        extra = {}
        if thinking:
            start = thinking_final_start(tokenizer, generated)
            extra['thinking_final_start'] = start
            visible = [] if start is None else generated[start:]
        answer = tokenizer.decode(visible, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        answers.append(answer)
        yield dict(question=question, answer=answer, input_positions=len(prefix) + len(suffix_ids),
                   object_positions=len(prefix), output_ids=generated, generation_budget=budget,
                   stop='eos' if generated[-1] in eos else 'length',
                   seconds=perf_counter() - started, **extra)
        if thinking and not answer.strip():
            return


def main():
    import torch
    from transformers import AutoTokenizer
    from scripts.qwen_market_ranker import MARKET_LAYERS

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base9', type=Path, required=True)
    cli.add_argument('--object', type=Path, required=True, help='one JSON matrix, unordered set panel, or financial input with fields')
    cli.add_argument('--question', action='append', required=True, help='repeat for follow-up turns')
    cli.add_argument('--arm', choices=('text', 'soft', 'place', 'coefficients', 'place_blank'), default='soft')
    cli.add_argument('--adapter', type=Path, help='override the selected tensor-perception checkpoint for the soft arm')
    cli.add_argument('--language', type=Path, help='optional grounded decoder LoRA checkpoint')
    cli.add_argument('--codec', type=Path, help='digit embedding checkpoint, also selects its notation for a digit mask')
    cli.add_argument('--max-new-tokens', type=int, help='explicit diagnostic cap, otherwise all remaining context')
    cli.add_argument('--thinking', action=argparse.BooleanOptionalAction, default=True,
                     help='use native reasoning and carry only final answers into subsequent turns')
    cli.add_argument('--seed', type=int, default=760)
    args = cli.parse_args()
    if args.max_new_tokens is not None and args.max_new_tokens <= 0:
        cli.error('--max-new-tokens must be positive')
    if args.adapter and args.arm != 'soft':
        cli.error('--adapter requires --arm soft')
    if args.arm == 'place' and not args.codec:
        cli.error('--arm place requires --codec')
    obj = json.loads(args.object.read_text(encoding='utf-8'))
    source = model_source(args.base9, MODEL_9B)
    device = torch.device('cuda')
    revision = REVISIONS[MODEL_9B]
    tok = AutoTokenizer.from_pretrained(source, revision=revision, use_fast=True)
    lm = load_qwen(source, revision, device, MARKET_LAYERS, False, attention_lora=True).requires_grad_(False).eval()
    numeric_path = (args.adapter or DEFAULT_ADAPTER) if args.arm == 'soft' else None
    adapter = load_adapter(numeric_path, device) if numeric_path is not None else None
    if args.arm in ('place', 'place_blank') and args.codec:
        from scripts.qwen_perception_places import load_places
        adapter = load_places(args.codec, device)
    language_parent = args.codec if args.arm in ('place', 'place_blank') else numeric_path
    torch.manual_seed(args.seed)
    with torch.inference_mode(), decoder_context(lm, args.language, language_parent):
        for row in converse(lm, tok, obj, args.question, args.arm, adapter, args.max_new_tokens, thinking=args.thinking):
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
