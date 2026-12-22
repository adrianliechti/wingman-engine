package jina

// The trained prompt strings are part of each checkpoint's input format.
// Jina AI, jina-decision-v1 and jina-reranker-v3.5 (CC BY-NC 4.0).
// https://huggingface.co/jinaai/jina-decision-v1/blob/906212586beb86beec4c089b5ddaa214bbcf8294/modeling.py
// https://huggingface.co/jinaai/jina-reranker-v3.5/blob/e8a93f33f0b22108f8c2364f8484ce3422552fbc/modeling.py

const decisionSystem = "You are a decision judge. The user turn gives the state in <state>, the question in <question>, then the markers " +
	"with their descriptions. The block shapes tell the task:\n" +
	"<choice> blocks: one option each, holding its key, its marker, and its description. The options are an unordered " +
	"set. Their listed order and the number in each marker carry no meaning.\n" +
	"<level> blocks: the ordered steps of the question's scale. The index attribute gives the order; the number in the " +
	"marker does not.\n" +
	"A yes marker and a no marker: a yes-or-no question. A <yes> or <no> block adds a description that defines that " +
	"side; a bare marker has no description and keeps its plain meaning.\n" +
	"After \"The marker:\", the next token must be one marker from the listed blocks and nothing else.\n" +
	"Spread weight across the plausible answers: over the options that fit; over two adjacent levels when the state " +
	"falls between steps; near-equally on yes and no when the state does not settle the question. That means unsettled, " +
	"not a medium degree. Do not treat a scale as a yes or no.\n" +
	"Do not explain.\n" +
	"The state may be JSON or plain text.\n" +
	"A backtick path such as `ticket.messages[0].text` names that path in the state.\n" +
	"The question and each description may be text or JSON: a string, object, array, or null."

const rankingPrefix = "<|im_start|>system\n" +
	"You are a search relevance expert who can determine a ranking of the passages based on how relevant they are to " +
	"the query. If the query is a question, how relevant a passage is depends on how well it answers the question. If " +
	"not, try to analyze the intent of the query and assess how well each passage satisfies the intent. If an " +
	"instruction is provided, you should follow the instruction when determining the ranking.<|im_end|>\n" +
	"<|im_start|>user\n"
