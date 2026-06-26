import {ChatGroq} from "@langchain/groq";
import {ChatPromptTemplate} from "@langchain/core/prompts";
import {StringOutputParser} from "@langchain/core/output_parsers";
import {MongoDBAtlasVectorSearch} from "@langchain/mongodb";
import {MongoClient} from "mongodb";
import {HuggingFaceInferenceEmbeddings} from "@langchain/community/embeddings/hf";
import {RunnableSequence,RunnablePassthrough} from "@langchain/core/runnables";
import * as dotenv from "dotenv";
import * as readline from "readline";
dotenv.config();

const formatDocumentAsString=(documents)=>{
    return documents.map((doc)=>doc.pageContent).join("\n\n");
};
async function runRAGPipeline(){
    console.log("Connecting to MongoDB...");
    const client=new MongoClient(process.env.MONGODB_URI);
    await client.connect();
    const collection=client.db("genai").collection("genai");

    const embeddings=new HuggingFaceInferenceEmbeddings({
        apiKey: process.env.HUGGINGFACEHUB_API_KEY,
        model: "sentence-transformers/all-MiniLM-L6-v2",
    });
    const vectorSearch=new MongoDBAtlasVectorSearch(embeddings,{
        collection: collection,
        indexName: "vector_index",
        textKey: "text",
        embeddingKey: "embedding",
    });
    const retriever=vectorSearch.asRetriever(3);
    const llm=new ChatGroq({
        apiKey: process.env.GROQ_API_KEY,
        model: "llama-3.1-8b-instant",
        temperature: 0,
    });
    const prompt = ChatPromptTemplate.fromTemplate(`
    Answer the question based ONLY on the following context.
    If you don't know the answer based on the context, just say "I don't see that on the menu."
    
    Context:
    {context}
    
    Question:
    {question}
  `);
  const ragChain= RunnableSequence.from([
    {
        context:retriever.pipe(formatDocumentAsString),
        question:new RunnablePassthrough(),
    },
    prompt,
    llm,
    new StringOutputParser(),
  ]);
  const rl=readline.createInterface({
    input: process.stdin,
    output: process.stdout,
    });
    console.log("AI: Hello! I can answer questions about the hostel menu. What would you like to ask? (Type 'exit' to quit)");
    const askQuestion=()=>{
        rl.question("You: ", async (userInput)=>{
            if(userInput.toLowerCase()==="exit"){
                await client.close();
                rl.close();
                return;
            }
            console.log("AI: Let me check the menu for you...");
            const response=await ragChain.invoke(userInput);
            console.log("AI: " + response);
            askQuestion();
        });
    }
    askQuestion();
}
runRAGPipeline().catch(console.error);
