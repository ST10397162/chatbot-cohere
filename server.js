import 'dotenv/config';
import express from 'express';
import cors from 'cors';
import { CohereClient } from 'cohere-ai';
import fs from 'fs/promises';
import path from 'path';

const app = express();
app.use(cors());
app.use(express.json());

// Check if API key is loaded
console.log("Loaded COHERE_API_KEY:", process.env.COHERE_API_KEY ? "✅ Exists" : "❌ Missing");

const cohere = new CohereClient({
  token: process.env.COHERE_API_KEY
});

// File to store document embeddings
const EMBEDDINGS_FILE = './documents/embeddings.json';

// Cosine similarity for vector comparison
function cosineSimilarity(vecA, vecB) {
  const dotProduct = vecA.reduce((sum, a, idx) => sum + a * vecB[idx], 0);
  const magA = Math.sqrt(vecA.reduce((sum, a) => sum + a * a, 0));
  const magB = Math.sqrt(vecB.reduce((sum, b) => sum + b * b, 0));
  return dotProduct / (magA * magB);
}

// Retrieve top K most similar documents
function getTopKDocuments(queryEmbedding, documents, k = 5) {
  const similarities = documents.map(doc => ({
    doc,
    score: cosineSimilarity(queryEmbedding, doc.embedding)
  }));
  similarities.sort((a, b) => b.score - a.score);
  return similarities.slice(0, k).map(item => item.doc);
}

// Load all JSON documents from the documents folder
async function loadDocuments() {
  const folderPath = './documents';
  const files = await fs.readdir(folderPath);
  const jsonFiles = files.filter(file => file.endsWith('.json'));

  const documents = [];

  for (const file of jsonFiles) {
    try {
      const content = await fs.readFile(path.join(folderPath, file), 'utf-8');
      const json = JSON.parse(content);

      json.forEach((item, index) => {
        documents.push({
          id: `${path.basename(file, '.json')}_${index}`,
          data: {
            title: item.title || `Document ${index + 1}`,
            snippet: item.content || ''
          }
        });
      });
    } catch (err) {
      console.error(`Error reading ${file}:`, err);
    }
  }

  console.log(`Loaded ${documents.length} documents`);
  return documents;
}

// Utility to pause between batch embedding requests
function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

// Embed documents in batches to avoid request limits
async function embedDocumentsInBatches(documents, batchSize = 96) {
  const allEmbeddings = [];

  for (let i = 0; i < documents.length; i += batchSize) {
    const batch = documents.slice(i, i + batchSize);
    console.log(`Embedding batch ${i / batchSize + 1} of ${Math.ceil(documents.length / batchSize)}...`);

    const response = await cohere.embed({
      texts: batch.map(doc => `${doc.data.title}. ${doc.data.snippet}`),
      model: 'embed-multilingual-v3.0',
      input_type: 'search_document'
    });

    allEmbeddings.push(...response.embeddings);
    await sleep(10000); // pause 10s to prevent rate limits
  }

  return allEmbeddings;
}

// Save embeddings to file
async function saveEmbeddingsToFile(documents) {
  const embeddingsData = documents.map(doc => ({
    id: doc.id,
    title: doc.data.title,
    snippet: doc.data.snippet,
    embedding: doc.embedding
  }));

  await fs.writeFile(EMBEDDINGS_FILE, JSON.stringify(embeddingsData, null, 2), 'utf-8');
  console.log(`Embeddings saved to ${EMBEDDINGS_FILE}`);
}

// Load embeddings from file if available
async function loadEmbeddingsFromFile() {
  try {
    const content = await fs.readFile(EMBEDDINGS_FILE, 'utf-8');
    const embeddingsData = JSON.parse(content);
    console.log(`Loaded ${embeddingsData.length} embeddings from ${EMBEDDINGS_FILE}`);
    return embeddingsData.map(item => ({
      id: item.id,
      data: { title: item.title, snippet: item.snippet },
      embedding: item.embedding
    }));
  } catch (err) {
    console.warn('No existing embeddings file found. Will compute embeddings.');
    return null;
  }
}

let cachedDocuments = [];

// Initialize documents on server start
async function initializeDocuments() {
  cachedDocuments = await loadEmbeddingsFromFile();
  if (!cachedDocuments) {
    const documents = await loadDocuments();
    console.log('Embedding documents...');
    const allEmbeddings = await embedDocumentsInBatches(documents);

    allEmbeddings.forEach((embedding, i) => {
      documents[i].embedding = embedding;
    });

    await saveEmbeddingsToFile(documents);
    cachedDocuments = documents;
    console.log('Embeddings ready.');
  }
}

initializeDocuments();

// Endpoint: generate response from user prompt
app.post('/generate', async (req, res) => {
  const { prompt } = req.body;
  if (!prompt) return res.status(400).json({ error: 'Prompt is required' });

  try {
    console.log('Embedding user prompt...');
    const embedResponse = await cohere.embed({
      texts: [prompt],
      model: 'embed-multilingual-v3.0',
      input_type: 'search_document'
    });

    const queryEmbedding = embedResponse.embeddings[0];
    const topDocuments = getTopKDocuments(queryEmbedding, cachedDocuments, 10);

    console.log(`Retrieved top ${topDocuments.length} documents.`);

    // Use current Cohere chat model
    const response = await cohere.chat({
      model: 'command-xlarge-nightly',
      message: prompt,
      documents: topDocuments.map(doc => ({
        text: `${doc.data.title}. ${doc.data.snippet}`
      })),
      preamble: 'You are a professional and friendly assistant. Answer questions using ONLY the information provided in the documents below. Keep answers clear, helpful, and concise. Do not provide unrelated information.',
      temperature: 0.3
    });

    console.log('Cohere chat response:', JSON.stringify(response, null, 2));

    res.json({
      text: response.text,
      citations: response.citations ?? []
    });

  } catch (err) {
    console.error('Error communicating with Cohere API:', err);
    res.status(500).json({ error: 'Cohere request failed' });
  }
});

// Endpoint: generate holiday itinerary (optional)
app.post('/holiday', async (req, res) => {
  const { userInput } = req.body;

  try {
    const response = await cohere.chat({
      model: 'command-xlarge-nightly',
      message: `Generate a holiday itinerary based on this request: "${userInput}". Format the response as Day-wise itinerary.`,
      temperature: 0.7,
      max_tokens: 1000
    });

    res.json({ itinerary: response.text });
  } catch (err) {
    console.error('Error:', err);
    res.status(500).json({ error: 'Failed to generate itinerary' });
  }
});

// Start server
const PORT = process.env.PORT || 5000;
app.listen(PORT, () => {
  console.log(`✅ Server running on http://localhost:${PORT}`);
});
