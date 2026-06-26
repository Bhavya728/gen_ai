import {ChatGroq} from "@langchain/groq";
import {ChatPromptTemplate} from "@langchain/core/prompts";
import {StringOutputParser} from "@langchain/core/output_parsers";
import * as dotenv from "dotenv";
dotenv.config();

async function runPipeline(){
    const llm=new ChatGroq({
        apiKey: process.env.GROQ_API_KEY,
        model: "llama-3.1-8b-instant",
        temperature: 0.7,
    });
    const prompt=ChatPromptTemplate.fromMessages([
        ["system", "You are a helpful, concise AI assistant. Answer in exactly 2 sentences."],
    ["human", "Tell me an interesting fact about {topic}."],
    ]);
    const parser = new StringOutputParser();
    const pipeline = prompt.pipe(llm).pipe(parser);

  console.log("Thinking...");
  const response = await pipeline.invoke({
    topic: "indian history",
  });
  console.log("\nAI Response:\n" + response);

}
runPipeline().catch(console.error);