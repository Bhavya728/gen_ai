import {ChatGroq} from "@langchain/groq";
import {ChatPromptTemplate,MessagesPlaceholder} from "@langchain/core/prompts";
import {StringOutputParser} from "@langchain/core/output_parsers";

import {RunnableWithMessageHistory} from "@langchain/core/runnables";
import  {InMemoryChatMessageHistory} from "@langchain/core/chat_history";
import * as dotenv from "dotenv";
import * as readline from "readline";
dotenv.config();

const messageHistories={};
function getMessageHistoryForSession(sessionId){
    if(!messageHistories[sessionId]){
        messageHistories[sessionId]=new InMemoryChatMessageHistory();
    }
    return messageHistories[sessionId];
}
async function runPipeline(){
    const llm=new ChatGroq({
        apiKey: process.env.GROQ_API_KEY,
        model: "llama-3.1-8b-instant",
        temperature: 0.7,
    });
    const prompt=ChatPromptTemplate.fromMessages([
        ["system", "You are a helpful AI assistant."],
    new MessagesPlaceholder("chat_history"), // The magic slot where history gets injected
    ["human", "{input}"], // The user's current question
    ]);
    const parser = new StringOutputParser();
    const pipeline = prompt.pipe(llm).pipe(parser);
    const conversationalPipeline = new RunnableWithMessageHistory({
        runnable: pipeline,
        getMessageHistory:getMessageHistoryForSession,
        inputMessagesKey: "input",
        historyMessagesKey: "chat_history",
    });
    const rl=readline.createInterface({
        input: process.stdin,
        output: process.stdout,
    });
  console.log("AI: Hello! I have a memory now. What would you like to talk about? (Type 'exit' to quit)");
  const askQuestion=()=>{
    rl.question("You: ", async (userInput)=>{
        if(userInput.toLowerCase()==="exit"){
            rl.close();
            return;
        }
        const response=await conversationalPipeline.invoke({
            input: userInput},
            {configurable:{sessionId:"user-session-1"}}
        );
        console.log("AI: " + response);
        askQuestion();
    });
  }
  askQuestion();
}
runPipeline().catch(console.error);