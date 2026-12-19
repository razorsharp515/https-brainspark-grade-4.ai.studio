import 'dotenv/config';
import express from 'express';
import type { Request, Response, NextFunction } from 'express';
import path from 'path';
import fs from 'fs';
import { GoogleGenAI } from '@google/genai';

const PORT = Number(process.env.PORT) || 3000;
const app = express();

app.set('trust proxy', 1);
app.use(express.json({ limit: '12mb' }));

const QUESTION_MODEL = 'gemini-helium';
const FAST_MODEL = 'gemini-helium';

// Simple per-IP in-memory rate limiter (50 Gemini requests per minute per client)
const rateBuckets = new Map<string, { count: number; resetAt: number }>();
const RATE_WINDOW_MS = 60_000;
const RATE_MAX_REQ = 50;

function geminiRateLimit(req: Request, res: Response, next: NextFunction): void {
  const key = req.ip || 'local';
  const now = Date.now();
  const entry = rateBuckets.get(key);
  if (!entry || now > entry.resetAt) {
    rateBuckets.set(key, { count: 1, resetAt: now + RATE_WINDOW_MS });
    next();
    return;
  }
  if (entry.count >= RATE_MAX_REQ) {
    res.status(429).json({
      error: 'You are going super fast! Please wait a few seconds before asking Gemini again.',
      code: 'RATE_LIMITED',
    });
    return;
  }
  entry.count += 1;
  next();
}

let cachedGeminiClient: GoogleGenAI | null = null;
let cachedGeminiKey = '';
let cachedAudioClient: GoogleGenAI | null = null;
let cachedAudioKey = '';

function getGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    return null;
  }
  if (!cachedGeminiClient || cachedGeminiKey !== apiKey) {
    cachedGeminiKey = apiKey;
    cachedGeminiClient = new GoogleGenAI({
      apiKey,
      httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
    });
  }
  return cachedGeminiClient;
}

// Audio transcription and TTS require v1beta (SDK 3.0+ defaults to v1).
function getAudioGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    return null;
  }
  if (!cachedAudioClient || cachedAudioKey !== apiKey) {
    cachedAudioKey = apiKey;
    cachedAudioClient = new GoogleGenAI({
      apiKey,
      apiVersion: 'v1beta',
      httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
    });
  }
  return cachedAudioClient;
}

function getErrorStatus(err: unknown): number {
  const status =
    (err as { status?: number; statusCode?: number })?.status ??
    (err as { statusCode?: number })?.statusCode;
  if (typeof status === 'number' && status >= 400 && status < 600) {
    return status;
  }
  return 502;
}

function getSafeErrorMessage(err: unknown): string {
  const raw = err instanceof Error ? err.message : String(err || 'Unknown Gemini API error');
  if (raw.includes('API_KEY_INVALID') || raw.includes('API key not valid')) {
    return 'Invalid Gemini API key. Check your key in Settings > Secrets.';
  }
  if (raw.includes('RESOURCE_EXHAUSTED') || raw.includes('429')) {
    return 'Gemini API quota reached. Please wait a moment and try again.';
  }
  return raw;
}

const QUESTION_SCHEMA = {
  type: 'object',
  properties: {
    topic: {
      type: 'string',
      description: 'Short CBSE/ICSE Grade 4 topic name matching the requested skill',
    },
    passage: {
      type: 'string',
      description: 'Optional 2-4 sentence reading passage (for English comprehension), else empty string',
    },
    question: {
      type: 'string',
      description: 'Clear, kid-friendly Grade 4 multiple-choice question',
    },
    options: {
      type: 'array',
      items: { type: 'string' },
      description: 'Exactly 4 distinct multiple-choice answer options',
    },
    correctIndex: {
      type: 'integer',
      description: 'Zero-based index (0, 1, 2, or 3) of the single correct option',
    },
    hint: {
      type: 'string',
      description: 'A gentle guiding micro-hint for an 8-year-old that does NOT reveal the final answer',
    },
    workedExample: {
      type: 'string',
      description: 'Clear 2-4 numbered step worked example showing how to solve this type of question',
    },
    explanation: {
      type: 'string',
      description: 'Short, warm 1-sentence explanation shown after submitting',
    },
  },
  required: [
    'topic',
    'passage',
    'question',
    'options',
    'correctIndex',
    'hint',
    'workedExample',
    'explanation',
  ],
};

const WORKSHEET_QUIZ_SCHEMA = {
  type: 'object',
  properties: {
    detectedTitle: {
      type: 'string',
      description: 'Concise title summarizing the uploaded textbook chapter or worksheet',
    },
    questions: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          ...QUESTION_SCHEMA.properties,
          difficulty: {
            type: 'integer',
            description: '1 for Warm-Up (Easy), 2 for Explorer (Medium), 3 for Champion (Hard)',
          },
        },
        required: [...QUESTION_SCHEMA.required, 'difficulty'],
      },
      description: 'Exactly 10 adaptive Grade 4 multiple-choice questions',
    },
  },
  required: ['detectedTitle', 'questions'],
};

const WORK_CHECK_SCHEMA = {
  type: 'object',
  properties: {
    readSteps: {
      type: 'string',
      description: 'Short summary of what handwritten numbers/words/steps were spotted on the scratchpad',
    },
    status: {
      type: 'string',
      enum: ['on_track', 'small_mistake', 'unclear'],
      description: 'Whether the rough work looks on track, has a fixable mistake, or is too messy/empty to read',
    },
    feedback: {
      type: 'string',
      description: 'Kind, encouraging 2-3 sentence teacher feedback pointing to the exact step to check WITHOUT giving away the final answer if not yet submitted',
    },
  },
  required: ['readSteps', 'status', 'feedback'],
};

const EXPLAIN_SCHEMA = {
  type: 'object',
  properties: {
    strongReasoning: {
      type: 'boolean',
      description: 'True if the student gave a genuine, mostly accurate explanation in their own words',
    },
    bonusXp: {
      type: 'integer',
      description: 'Bonus XP earned (0, 10, or 15)',
    },
    feedback: {
      type: 'string',
      description: 'Short, cheerful 1-2 sentence response praising their thinking or gently sharpening the key idea',
    },
  },
  required: ['strongReasoning', 'bonusXp', 'feedback'],
};

const SUBJECT_PROMPTS: Record<string, string> = {
  math: 'Grade 4 Mathematics & Logic (Indian CBSE/ICSE syllabus: multi-digit operations, fractions, patterns, time & calendar, perimeter & shapes, money in ₹, and practical word problems)',
  english: 'Grade 4 English Grammar & Comprehension (Indian CBSE/ICSE syllabus: nouns, pronouns, verbs & tenses, adjectives, adverbs, articles, prepositions, punctuation, synonyms/antonyms, or short comprehension passage)',
  evs: 'Grade 4 General Science / EVS (Indian CBSE/ICSE syllabus: plants & photosynthesis, human body & teeth, states of matter, food & digestion, force & energy, solar system & Earth)',
};

const DIFFICULTY_PROMPTS: Record<number, string> = {
  1: 'Level 1 (Warm-Up / Easy): friendly single-step concept, gentle numbers, crystal clear wording.',
  2: 'Level 2 (Explorer / Grade 4 Standard): classic CBSE/ICSE Grade 4 classroom/unit-test question.',
  3: 'Level 3 (Champion / Challenge): multi-step reasoning or clever Grade 4 Olympiad-style question.',
};

app.get('/api/health', (_req, res) => {
  res.json({
    ok: true,
    geminiConfigured: Boolean(getGeminiClient()),
  });
});

app.post('/api/gemini/question', geminiRateLimit, async (req, res) => {
  const ai = getGeminiClient();
  if (!ai) {
    res.status(503).json({
      error: 'Gemini API key is not configured on the server. Add GEMINI_API_KEY in Settings > Secrets.',
      code: 'GEMINI_NOT_CONFIGURED',
    });
    return;
  }

  const subject =
    typeof req.body?.subject === 'string' && SUBJECT_PROMPTS[req.body.subject]
      ? req.body.subject
      : 'math';
  const rawDiff = Number(req.body?.difficulty);
  const difficulty = rawDiff === 2 || rawDiff === 3 ? rawDiff : 1;
  const topicFocus =
    typeof req.body?.topicFocus === 'string' ? req.body.topicFocus.trim().slice(0, 80) : '';
  const skillId =
    typeof req.body?.skillId === 'string' ? req.body.skillId.trim().slice(0, 64) : '';
  const recentQuestions = Array.isArray(req.body?.recentQuestions)
    ? (req.body.recentQuestions.filter((q: unknown) => typeof q === 'string').slice(-6) as string[])
    : [];

  const avoidText =
    recentQuestions.length > 0
      ? `Do NOT repeat or closely paraphrase these recent questions:\n- ${recentQuestions.join('\n- ')}`
      : '';

  const prompt = `Create ONE fresh, engaging multiple-choice question for an 8-year-old Indian Grade 4 student.
Subject: ${SUBJECT_PROMPTS[subject]}
Difficulty: ${DIFFICULTY_PROMPTS[difficulty]}
${topicFocus ? `Target skill/topic (keep "topic" equal to "${topicFocus}"): ${topicFocus}` : ''}
${avoidText}

Quality rules:
- Double-check all arithmetic, grammar, and scientific facts before choosing correctIndex.
- Use Indian context naturally where appropriate (Rupees ₹, metres/km/kg, Indian names and everyday life).
- Keep the tone cheerful, crisp, and easy for an 8-year-old to read on a laptop screen.
- Provide exactly 4 distinct options with only ONE unambiguously correct answer.
- In "hint", give a tiny guiding clue WITHOUT revealing the answer or option number.
- In "workedExample", write 2-4 concise numbered steps separated by newlines.
- If no reading passage is needed, set "passage" to "".`;

  try {
    const thinkingLevel = difficulty === 3 ? 'medium' : 'low';
    const interaction = await ai.interactions.create({
      model: QUESTION_MODEL,
      input: prompt,
      system_instruction:
        'You are an expert Indian CBSE/ICSE Grade 4 educator creating verified, age-appropriate quiz questions. Keep JSON concise and accurate.',
      generation_config: { thinking_level: thinkingLevel },
      response_format: {
        type: 'text',
        mime_type: 'application/json',
        schema: QUESTION_SCHEMA,
      },
      store: false,
    });

    const jsonText = interaction.output_text?.trim();
    if (!jsonText) {
      res.status(502).json({ error: 'Gemini returned an empty response.' });
      return;
    }

    const parsed = JSON.parse(jsonText);
    const options = Array.isArray(parsed.options)
      ? parsed.options.map((o: unknown) => String(o)).slice(0, 4)
      : [];

    if (options.length < 4 || !parsed.question) {
      res.status(502).json({ error: 'Gemini returned an incomplete question.' });
      return;
    }

    const correctIndex = Math.min(3, Math.max(0, Number(parsed.correctIndex) || 0));

    res.json({
      id: `ai-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      subject,
      skillId: skillId || undefined,
      difficulty,
      source: 'gemini',
      topic: String(topicFocus || parsed.topic || 'General Practice').trim(),
      passage: typeof parsed.passage === 'string' ? parsed.passage.trim() : '',
      question: String(parsed.question).trim(),
      options,
      correctIndex,
      hint: String(parsed.hint || 'Read every clue in the question carefully!').trim(),
      workedExample: String(parsed.workedExample || '').trim(),
      explanation: String(parsed.explanation || 'Great effort!').trim(),
    });
  } catch (err) {
    res.status(getErrorStatus(err)).json({ error: getSafeErrorMessage(err) });
  }
});

app.post('/api/gemini/hint', geminiRateLimit, async (req, res) => {
  const ai = getGeminiClient();
  if (!ai) {
    res.status(503).json({
      error: 'Gemini API key is not configured on the server.',
      code: 'GEMINI_NOT_CONFIGURED',
    });
    return;
  }

  const question = req.body?.question;
  if (!question || typeof question.question !== 'string' || !Array.isArray(question.options)) {
    res.status(400).json({ error: 'Invalid question payload for hint request.' });
    return;
  }

  const hintLevel = Number(req.body?.hintLevel) === 2 ? 2 : 1;
  const optionsText = question.options
    .slice(0, 4)
    .map((o: unknown, i: number) => `(${i + 1}) ${String(o)}`)
    .join(' | ');
  const correctIdx = Math.min(3, Math.max(0, Number(question.correctIndex) || 0));
  const correctText = String(question.options[correctIdx] ?? '');

  const prompt = `${question.passage ? `Passage: "${String(question.passage)}"\n` : ''}Question: ${question.question}
Options: ${optionsText}
[Private teacher context only — NEVER say or quote this answer or option number: Option #${correctIdx + 1}: "${correctText}"]

Provide Hint Level ${hintLevel}:
${
  hintLevel === 1
    ? '- Give ONE tiny, encouraging micro-hint (1-2 short sentences) that points the student to the right concept or clue in the question.'
    : '- Give the NEXT concrete first step the student can try on their digital scratchpad, while still leaving the final answer for them to discover!'
}`;

  try {
    const interaction = await ai.interactions.create({
      model: FAST_MODEL,
      input: prompt,
      system_instruction:
        'You are Hint Coach, a kind, upbeat tutor for an 8-year-old Grade 4 student in India. Keep hints short, simple, and playful. Never reveal the final answer, eliminate down to one option, or state the option number.',
      generation_config: { thinking_level: 'low' },
      store: false,
    });

    const hint = interaction.output_text?.trim();
    if (!hint) {
      res.status(502).json({ error: 'Could not generate a hint right now.' });
      return;
    }

    res.json({ hint, hintLevel });
  } catch (err) {
    res.status(getErrorStatus(err)).json({ error: getSafeErrorMessage(err) });
  }
});

app.post('/api/gemini/check-work', geminiRateLimit, async (req, res) => {
  const ai = getGeminiClient();
  if (!ai) {
    res.status(503).json({
      error: 'Gemini API key is not configured on the server.',
      code: 'GEMINI_NOT_CONFIGURED',
    });
    return;
  }

  const imageBase64 = typeof req.body?.imageBase64 === 'string' ? req.body.imageBase64.trim() : '';
  const question = req.body?.question;
  const alreadySubmitted = Boolean(req.body?.submitted);

  if (!imageBase64 || !question || typeof question.question !== 'string') {
    res.status(400).json({ error: 'Missing scratchpad drawing or question details.' });
    return;
  }

  const correctIdx = Math.min(3, Math.max(0, Number(question.correctIndex) || 0));
  const correctText = Array.isArray(question.options) ? String(question.options[correctIdx] ?? '') : '';

  const prompt = `Look carefully at this 8-year-old Grade 4 student's handwritten digital scratchpad drawing for the following question:
Question: ${question.question}
${alreadySubmitted ? `The student already submitted and the correct answer is "${correctText}".` : `[Private teacher context: the correct answer is "${correctText}". Do NOT reveal this final answer yet!]`}

Instructions:
1. Read whatever handwritten numbers, carry marks, diagrams, or words appear in the drawing.
2. Put a brief summary of what you read in "readSteps" (e.g., "Added 1,245 + 350 and wrote 1,585").
3. Set "status" to:
   - "on_track" if their steps/setup are correct so far
   - "small_mistake" if there is a specific error (e.g., wrong carry, misaligned place value, wrong operation)
   - "unclear" if the drawing is blank or too messy to read
4. Give warm, encouraging 2-3 sentence feedback in "feedback" pointing to the exact step to double-check without spoiling the final answer (unless alreadySubmitted is true).`;

  try {
    const interaction = await ai.interactions.create({
      model: QUESTION_MODEL,
      input: [
        { type: 'image', mime_type: 'image/jpeg', data: imageBase64 },
        { type: 'text', text: prompt },
      ],
      system_instruction:
        'You are a patient, encouraging Grade 4 math and science tutor examining a student’s rough scratchpad work made with a laptop trackpad.',
      response_format: {
        type: 'text',
        mime_type: 'application/json',
        schema: WORK_CHECK_SCHEMA,
      },
      store: false,
    });

    const jsonText = interaction.output_text?.trim();
    if (!jsonText) {
      res.status(502).json({ error: 'Could not read the scratchpad drawing.' });
      return;
    }

    const parsed = JSON.parse(jsonText);
    res.json({
      readSteps: String(parsed.readSteps || 'Checked your scratchpad.').trim(),
      status: ['on_track', 'small_mistake', 'unclear'].includes(parsed.status)
        ? parsed.status
        : 'unclear',
      feedback: String(parsed.feedback || 'Keep working step by step — you have got this!').trim(),
    });
  } catch (err) {
    res.status(getErrorStatus(err)).json({ error: getSafeErrorMessage(err) });
  }
});

app.post('/api/gemini/explain', geminiRateLimit, async (req, res) => {
  const ai = getGeminiClient();
  if (!ai) {
    res.status(503).json({
      error: 'Gemini API key is not configured on the server.',
      code: 'GEMINI_NOT_CONFIGURED',
    });
    return;
  }

  const questionText = typeof req.body?.question === 'string' ? req.body.question.trim() : '';
  const correctAnswer = typeof req.body?.correctAnswer === 'string' ? req.body.correctAnswer.trim() : '';
  const studentExplanation =
    typeof req.body?.studentExplanation === 'string'
      ? req.body.studentExplanation.trim().slice(0, 400)
      : '';

  if (!questionText || !studentExplanation) {
    res.status(400).json({ error: 'Please write a short sentence explaining your thinking.' });
    return;
  }

  const prompt = `An 8-year-old Grade 4 student just answered this question correctly and explained their reasoning!
Question: ${questionText}
Correct Answer: ${correctAnswer}
Student's Explanation: "${studentExplanation}"

Evaluate warmly:
- Set "strongReasoning" to true if they showed real understanding (even with simple kid spelling/grammar!).
- Set "bonusXp" to 15 for a clear, accurate explanation, 10 for a good partial effort, or 0 only if it's pure nonsense/empty.
- Write 1-2 cheerful sentences in "feedback" celebrating their thinking and gently polishing any missed detail.`;

  try {
    const interaction = await ai.interactions.create({
      model: FAST_MODEL,
      input: prompt,
      system_instruction: 'You are a warm Indian Grade 4 teacher encouraging students to explain their reasoning.',
      generation_config: { thinking_level: 'low' },
      response_format: {
        type: 'text',
        mime_type: 'application/json',
        schema: EXPLAIN_SCHEMA,
      },
      store: false,
    });

    const jsonText = interaction.output_text?.trim();
    if (!jsonText) {
      res.status(502).json({ error: 'Could not review your explanation right now.' });
      return;
    }
    const parsed = JSON.parse(jsonText);
    const bonusXp = [0, 10, 15].includes(Number(parsed.bonusXp)) ? Number(parsed.bonusXp) : 10;
    res.json({
      strongReasoning: Boolean(parsed.strongReasoning),
      bonusXp,
      feedback: String(parsed.feedback || 'Great job putting your thinking into words!').trim(),
    });
  } catch (err) {
    res.status(getErrorStatus(err)).json({ error: getSafeErrorMessage(err) });
  }
});

app.post('/api/gemini/doubt', geminiRateLimit, async (req, res) => {
  const ai = getGeminiClient();
  if (!ai) {
    res.status(503).json({
      error: 'Gemini API key is not configured on the server. Add GEMINI_API_KEY in Settings > Secrets.',
      code: 'GEMINI_NOT_CONFIGURED',
    });
    return;
  }

  const doubt = typeof req.body?.doubt === 'string' ? req.body.doubt.trim().slice(0, 400) : '';
  const question = req.body?.question;
  const submitted = Boolean(req.body?.submitted);
  const selectedOption =
    typeof req.body?.selectedOption === 'number' && req.body.selectedOption >= 0 && req.body.selectedOption <= 3
      ? req.body.selectedOption
      : null;
  const rawHistory = Array.isArray(req.body?.history) ? req.body.history.slice(-6) : [];

  if (!doubt) {
    res.status(400).json({ error: 'Please type your question for your study buddy.' });
    return;
  }

  const hasQuestionContext = Boolean(question && typeof question.question === 'string');
  const optionsList =
    hasQuestionContext && Array.isArray(question.options)
      ? question.options
          .slice(0, 4)
          .map((opt: unknown, i: number) => `${i + 1}) ${String(opt)}`)
          .join('  |  ')
      : '';
  const correctIdx =
    hasQuestionContext && typeof question.correctIndex === 'number'
      ? Math.min(3, Math.max(0, question.correctIndex))
      : 0;
  const correctOptionText =
    hasQuestionContext && Array.isArray(question.options) ? String(question.options[correctIdx] ?? '') : '';

  const contextLines: string[] = [];
  if (hasQuestionContext) {
    contextLines.push(`Subject: ${String(question.subject || 'Grade 4')} | Topic: ${String(question.topic || 'Practice')}`);
    if (question.passage) {
      contextLines.push(`Passage: "${String(question.passage).slice(0, 600)}"`);
    }
    contextLines.push(`Current Question: ${String(question.question).slice(0, 500)}`);
    if (optionsList) contextLines.push(`Options: ${optionsList}`);
    if (submitted) {
      contextLines.push(`Status: Student has already submitted. Correct answer is Option ${correctIdx + 1}: "${correctOptionText}".`);
      if (selectedOption !== null && Array.isArray(question.options)) {
        contextLines.push(`Student chose Option ${selectedOption + 1}: "${String(question.options[selectedOption] ?? '')}".`);
      }
      if (question.workedExample) {
        contextLines.push(`Reference Steps: ${String(question.workedExample).slice(0, 400)}`);
      }
    } else {
      contextLines.push(
        `Status: Student has NOT submitted yet. [Private teacher context: correct answer is "${correctOptionText}". Do NOT reveal the final answer or option number! Guide them clearly step by step so they can solve it themselves.]`
      );
    }
  }

  const historyText = rawHistory
    .filter(
      (item: { role?: unknown; text?: unknown }) =>
        (item?.role === 'user' || item?.role === 'assistant') && typeof item?.text === 'string'
    )
    .map(
      (item: { role: 'user' | 'assistant'; text: string }) =>
        `${item.role === 'user' ? 'Student' : 'Buddy'}: ${item.text.trim().slice(0, 350)}`
    )
    .join('\n');

  const prompt = `${contextLines.length > 0 ? `--- CURRENT STUDY CONTEXT ---\n${contextLines.join('\n')}\n---\n\n` : ''}${
    historyText ? `Recent chat:\n${historyText}\n\n` : ''
  }Student's doubt: "${doubt}"

Reply in a friendly, cool, encouraging voice suited for an 8-year-old Indian CBSE/ICSE Grade 4 student:
- Keep it short, clear, and accurate (2-5 crisp sentences or short numbered steps).
- Use simple everyday Indian examples (₹, cricket, mangoes, notebooks) if helpful.
- Never use heavy markdown headers. Clean plain text with short line breaks is best.`;

  try {
    const interaction = await ai.interactions.create({
      model: FAST_MODEL,
      input: prompt,
      system_instruction:
        'You are Kai, a cool, supportive Roblox-style Grade 4 study buddy and doubt solver for Indian CBSE/ICSE students. Give crystal-clear, accurate, age-appropriate explanations. Before a student submits an answer, teach the method and give helpful clues without spoiling the final answer option.',
      generation_config: { thinking_level: 'low' },
      store: false,
    });

    const reply = interaction.output_text?.trim();
    if (!reply) {
      res.status(502).json({ error: 'Could not think of a reply right now. Please try again.' });
      return;
    }

    res.json({ reply });
  } catch (err) {
    res.status(getErrorStatus(err)).json({ error: getSafeErrorMessage(err) });
  }
});

app.post('/api/gemini/speak', geminiRateLimit, async (req, res) => {
  const audioAi = getAudioGeminiClient();
  if (!audioAi) {
    res.status(503).json({
      error: 'Gemini API key is not configured on the server.',
      code: 'GEMINI_NOT_CONFIGURED',
    });
    return;
  }

  const rawText = typeof req.body?.text === 'string' ? req.body.text.trim() : '';
  const cleanedText = rawText.replace(/\s+/g, ' ').slice(0, 650);
  if (!cleanedText) {
    res.status(400).json({ error: 'No text provided to speak.' });
    return;
  }

  const style =
    typeof req.body?.style === 'string' && req.body.style.trim()
      ? req.body.style.trim().slice(0, 120)
      : 'Friendly, upbeat young study buddy explaining clearly to an 8-year-old student';

  try {
    const interaction = await audioAi.interactions.create({
      model: 'gemini-3.8-flash-lite-tts',
      input: [
        {
          type: 'text',
          text: cleanedText,
          annotations: [
            {
              type: 'speech_metadata',
              style,
            },
          ],
        },
      ],
      response_format: { type: 'audio' },
      generation_config: {
        speech_config: [
          {
            language: 'en-US',
            voice: 'Puck',
          },
        ],
      },
      store: false,
    });

    const audio = interaction.output_audio;
    if (!audio?.data) {
      res.status(502).json({ error: 'Could not synthesize voice audio right now.' });
      return;
    }

    res.json({
      audioBase64: audio.data,
      mimeType: audio.mime_type || 'audio/wav',
    });
  } catch (err) {
    res.status(getErrorStatus(err)).json({ error: getSafeErrorMessage(err) });
  }
});

app.post('/api/gemini/transcribe', geminiRateLimit, async (req, res) => {
  const audioAi = getAudioGeminiClient();
  if (!audioAi) {
    res.status(503).json({
      error: 'Gemini API key is not configured on the server.',
      code: 'GEMINI_NOT_CONFIGURED',
    });
    return;
  }

  const audioBase64 = typeof req.body?.audioBase64 === 'string' ? req.body.audioBase64.trim() : '';
  const rawMime = typeof req.body?.mimeType === 'string' ? req.body.mimeType.trim().toLowerCase() : 'audio/webm';
  const baseMime = rawMime.split(';')[0].trim();
  const allowedMimes = ['audio/webm', 'audio/mp4', 'audio/ogg', 'audio/wav', 'audio/mpeg', 'audio/mp3'];
  const mimeType = allowedMimes.includes(baseMime) ? baseMime : 'audio/webm';

  if (!audioBase64) {
    res.status(400).json({ error: 'No audio recording received.' });
    return;
  }

  try {
    const interaction = await audioAi.interactions.create({
      model: 'gemini-3.5-transcribe',
      input: [
        {
          type: 'audio',
          data: audioBase64,
          mime_type: mimeType,
        },
        {
          type: 'text',
          text: 'Transcribe this child student question accurately into plain English text. Return only the spoken words.',
        },
      ],
      store: false,
    });

    const transcript = interaction.output_text?.trim() || '';
    res.json({ text: transcript });
  } catch (err) {
    res.status(getErrorStatus(err)).json({ error: getSafeErrorMessage(err) });
  }
});

app.post('/api/gemini/worksheet', geminiRateLimit, async (req, res) => {
  const ai = getGeminiClient();
  if (!ai) {
    res.status(503).json({
      error: 'Gemini API key is not configured on the server. Add GEMINI_API_KEY in Settings > Secrets.',
      code: 'GEMINI_NOT_CONFIGURED',
    });
    return;
  }

  const imageBase64 = typeof req.body?.imageBase64 === 'string' ? req.body.imageBase64.trim() : '';
  const imageMimeType = typeof req.body?.imageMimeType === 'string' ? req.body.imageMimeType.trim() : '';
  const pastedText =
    typeof req.body?.pastedText === 'string' ? req.body.pastedText.trim().slice(0, 20000) : '';
  const title =
    typeof req.body?.title === 'string' ? req.body.title.trim().slice(0, 100) : 'Worksheet Quiz';

  const allowedMimes = ['image/jpeg', 'image/png', 'image/webp'];
  if (!imageBase64 && !pastedText) {
    res.status(400).json({ error: 'Please upload a worksheet/textbook photo or paste chapter text.' });
    return;
  }
  if (imageBase64 && !allowedMimes.includes(imageMimeType)) {
    res.status(400).json({ error: 'Unsupported image format. Please use JPG, PNG, or WebP.' });
    return;
  }

  const inputBlocks: Array<
    { type: 'image'; mime_type: string; data: string } | { type: 'text'; text: string }
  > = [];

  if (imageBase64 && imageMimeType) {
    inputBlocks.push({
      type: 'image',
      mime_type: imageMimeType,
      data: imageBase64,
    });
  }

  inputBlocks.push({
    type: 'text',
    text: `Analyze the provided Grade 4 Indian CBSE/ICSE school textbook chapter / worksheet ${
      pastedText ? `and text:\n"""\n${pastedText}\n"""` : ''
    }

Generate an adaptive 10-question multiple-choice quiz based closely on the concepts shown:
- 3 Warm-Up questions (difficulty: 1)
- 4 Explorer questions (difficulty: 2)
- 3 Champion questions (difficulty: 3)

For every question:
- Verify the answer carefully so correctIndex (0-3) is 100% accurate.
- Provide exactly 4 options.
- Include a non-spoiler micro-hint for an 8-year-old.
- Include a concise 2-4 step workedExample.
- Include a cheerful 1-sentence explanation.
- Set "passage" to "" when not needed.
Suggested title: "${title || 'Worksheet Quiz'}"`,
  });

  try {
    const interaction = await ai.interactions.create({
      model: QUESTION_MODEL,
      input: inputBlocks,
      system_instruction:
        'You are an expert Indian CBSE/ICSE Grade 4 teacher turning textbook pages and worksheets into accurate, engaging adaptive quizzes.',
      response_format: {
        type: 'text',
        mime_type: 'application/json',
        schema: WORKSHEET_QUIZ_SCHEMA,
      },
      store: false,
    });

    const jsonText = interaction.output_text?.trim();
    if (!jsonText) {
      res.status(502).json({ error: 'Gemini returned an empty quiz response.' });
      return;
    }

    const parsed = JSON.parse(jsonText);
    const rawQuestions = Array.isArray(parsed.questions) ? parsed.questions : [];
    const questions = rawQuestions
      .slice(0, 10)
      .filter(
        (q: { question?: unknown; options?: unknown }) =>
          typeof q?.question === 'string' && Array.isArray(q?.options)
      )
      .map((q: Record<string, unknown>, idx: number) => ({
        id: `custom-${Date.now()}-${idx}`,
        subject: 'custom',
        source: 'gemini-worksheet',
        difficulty: Math.min(3, Math.max(1, Number(q.difficulty) || 2)) as 1 | 2 | 3,
        topic: String(q.topic || title || 'Worksheet Practice').trim().slice(0, 80),
        passage: typeof q.passage === 'string' ? q.passage.trim() : '',
        question: String(q.question).trim().slice(0, 800),
        options: (q.options as unknown[]).map((o) => String(o)).slice(0, 4),
        correctIndex: Math.min(3, Math.max(0, Number(q.correctIndex) || 0)),
        hint: String(q.hint || 'Look carefully at the key words in the question.').trim(),
        workedExample: String(q.workedExample || '').trim(),
        explanation: String(q.explanation || 'Well done!').trim(),
      }));

    if (questions.length === 0) {
      res.status(502).json({
        error: 'Could not extract valid questions from that content. Try a clearer photo or more text.',
      });
      return;
    }

    res.json({
      id: `quiz-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      title: String(parsed.detectedTitle || title || 'Worksheet Quiz').trim().slice(0, 120),
      questionCount: questions.length,
      createdAt: new Date().toISOString(),
      questions,
    });
  } catch (err) {
    res.status(getErrorStatus(err)).json({ error: getSafeErrorMessage(err) });
  }
});

async function startServer() {
  const isProd = process.env.NODE_ENV === 'production';

  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      const indexFile = path.join(distDir, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Build output not found. Run npm run build first.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`BrainSpark Grade 4 server running on http://localhost:${PORT}`);
  });
}

startServer();
