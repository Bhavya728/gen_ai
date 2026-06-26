import {RecursiveCharacterTextSplitter} from "@langchain/textsplitters";
import {MongoDBAtlasVectorSearch} from "@langchain/mongodb";
import {MongoClient} from "mongodb";
import { HuggingFaceInferenceEmbeddings } from "@langchain/community/embeddings/hf";
import {Document} from "@langchain/core/documents";
import * as dotenv from "dotenv";
dotenv.config();

const rawHostelMenu = `
Hostel Mess Weekly Menu:
Monday Lunch: Paneer Butter Masala, Roti, Rice, Dal Fry.
Monday Dinner: Chicken Curry (Non-veg), Soya Chaap (Veg), Rice, Roti.
Tuesday Lunch: Rajma Chawal, Raita, Mixed Veg.
Tuesday Dinner: Aloo Gobi, Dal Makhani, Roti, Gulab Jamun.
Wednesday Lunch: Chole Bhature, Lassi, Pulao.
Wednesday Dinner: Egg Curry, Matar Paneer, Roti, Rice.
Thursday Lunch: Kadhi Pakora, Jeera Rice, Bhindi Fry.
Thursday Dinner: Mutton Curry (Non-veg), Shahi Paneer (Veg), Naan.
Friday Lunch: Dal Tadka, Rice, Mix Veg, Papad.
Friday Dinner: Fish Fry, Veg Korma, Roti.
Saturday Lunch: Khichdi, Kadhi, Aloo Chokha.
Saturday Dinner: Pizza, Pasta, Garlic Bread.
Sunday Lunch: Special Biryani (Veg/Non-veg), Raita.
Sunday Dinner: Sandwiches, Soup, Cutlets.
`;

async function ingestData() {
    console.log("Starting data ingestion...");
    const splitter = new RecursiveCharacterTextSplitter({
        chunkSize: 100,
        chunkOverlap: 20,
    });
    const docs=await splitter.splitDocuments([new Document({pageContent: rawHostelMenu,metadata: {source: "hostel_menu.txt"}})]);
    console.log(`Split into ${docs.length} chunks.`);
    const embeddings = new HuggingFaceInferenceEmbeddings({
        apiKey: process.env.HUGGINGFACEHUB_API_KEY,
        model: "sentence-transformers/all-MiniLM-L6-v2",
    });
    console.log("Connecting to MongoDB...");
    const client = new MongoClient(process.env.MONGODB_URI);
    await client.connect();

    const collection=client.db("genai").collection("genai");
    console.log("Creating MongoDB Atlas Vector Search...");
    await MongoDBAtlasVectorSearch.fromDocuments(docs,embeddings,{
        collection: collection,
        indexName: "vector_index",
        textKey: "text",
        embeddingKey: "embedding",
    });
    console.log("Data ingestion completed.");
    await client.close();
}
ingestData().catch(console.error);