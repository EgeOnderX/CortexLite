# CortexLite

CortexLite is a lightweight, fully offline neural network-based text generation model built entirely from scratch in Python. The primary goal of this project is to develop a functional artificial intelligence without relying on heavy machine learning frameworks such as PyTorch or TensorFlow. By minimizing external library dependencies—requiring only `numpy`—CortexLite maintains a minimal footprint while delivering optimized, pure-CPU matrix operations.

## Project Evolution: From N-Grams to Neural Networks

This project can be considered the more advanced successor to [DumbGpt](https://github.com/EgeOnderX/DumbGpt). 

While DumbGpt was an experimental approach based on multi-dimensional N-gram architecture and dynamic context fallback trees, CortexLite represents a effort to build a functional, neural-based artificial intelligence. Instead of mapping exact statistical sequences, CortexLite uses continuous word embeddings, a hidden layer, and a custom implementation of the Adam optimizer to understand and generate text.

## Core Features

*   **Zero Heavy Frameworks:** Operates entirely without PyTorch, TensorFlow, or Keras. The math is handled directly through NumPy to ensure high efficiency and low overhead.
*   **Offline Inference:** Once trained, the model operates 100% offline. No internet connection is required to generate responses.
*   **Dynamic Vocabulary:** The model automatically expands its neural matrices and vocabulary size when exposed to new words.
*   **Built-in Web Scraper:** Features an integrated, safe crawler for Simple Wikipedia to automate the ingestion of training data.

## Interactive Commands

Once the CortexLite terminal is running, you can control the engine using the following commands:

*   `/eat` - Fetches and trains the model on one random Simple Wikipedia article.
*   `/eat <number>` - Fetches and trains on a specified number of random articles (e.g., `/eat 5`).
*   `/eat <topic>` - Searches Simple Wikipedia for a specific topic and trains the model on the top result (e.g., `/eat physics`).
*   `/eat <topic> <number>` - Searches for a topic and trains on the top `N` results (e.g., `/eat biology 3`) (Note: If you enter a year like /eat 1918, it will interpret it as 1918 random articles. Therefore, type /eat 1918 1 instead).
*   `/train` - Switches the terminal into manual interactive training mode. Any text you paste will be used to train the neural network weights.
*   `/stoptrain` - Exits training mode and returns to standard chat/generation mode.
*   `/stats` - Displays current neural network statistics, including total vocabulary size and active parameter count.
*   `/save` - Manually forces a save of the current brain state.
*   `/clear` - Completely wipes the model's memory, deleting the existing brain state and starting fresh.
*   `/exit` - Safely saves the current brain state to disk and terminates the program.

## Under the Hood

### Brain Storage and State Persistence
CortexLite features persistent memory. The entire state of the neural network (including the embedding matrices, hidden weights, biases, and optimizer momentums) is serialized and saved using Python's native `pickle` module. 

By default, the state is saved to a file named `CortexLite.brain` in the root directory. This file is automatically loaded upon startup and continuously updated after successful `/eat` or `/train` operations. 

### Network Resilience (HTTP 429 Handling)
When utilizing the `/eat` command to scrape data from the Simple Wikipedia API, CortexLite implements polite scraping protocols. If the server responds with an HTTP 429 (Too Many Requests) error, the `WikipediaFetcher` class intercepts the exception. It then initiates an incremental backoff algorithm, calculating a specific wait time (`attempt_number * 4` seconds), pauses execution, and automatically retries the request. This ensures the training process does not crash due to API rate limits.

(Note: Using /eat with a very large number or 10+ articles at once might get your IP banned by the Wikipedia API for 13-15 seconds. Don't worry, it's not an issue.)

## License

This project is licensed under the **Apache License 2.0**. You are free to use, modify, and distribute the software, provided you include the original copyright notice and state any significant changes made to the code.

---

### Developer Note

During testing of the pre-trained 2.2-million-parameter version, the model provided accurate definitions for technical terms (e.g., inputting "What is python" generated "is an open source programming language," while terms like "CPU", "RAM", and "motherboard" were successfully explained).


Normally, I was going to provide a pre-trained `CortexLite.brain` file alongside this repository containing roughly 2.2 million parameters. It was working incredibly well—for example, if you typed "Python", it would successfully generate a response like "is an open source programming language". However, in my absolute brilliance, I decided to teach it just a little bit more before uploading. I accidentally fed the model 100 articles about the actual Python snake... and completely destroyed the model weights. 😅 You'll have to train your own brain file from scratch! (Maybe I will add it soon...)
