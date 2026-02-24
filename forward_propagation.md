---
tags:
  - nlp
  - machine-learning
  - llm
  - course-notes
date: 2026-02-23
youtube link: https://www.youtube.com/watch?v=n8weplhwUx8
status: in-progress
---


- element wise functions
- fixed window neural LMs
- recurrent neural LM
- transformer: self-attention

composition funciton:
- input: sequence of d-dimensional embeddings which is associated with the tokens of the prefix
- output: a single vector representing the entire prefix 

a simplest composition function example:
- element-wise sum:  just adding up the embeddings
	- x = words embeddings in the sequence
	- problems:
		- so my favourite llm is will be the same result of llm is my favourite. causing confusion for prediction
- fixed window neural LM / concatenation: 
	- concatenate the last n tokens
	- eg: size of 4, only concatenate the last 4 tokens, if more, just trunk them
		- once have the concatenated result, we have a hidden layer to apply something similar ? to softmax layer to apply weight matrix. we will project this into  ..? 
		- ![[Pasted image 20260223183457.png]]
	- problems
		- if each vector is 4 dimensional, the concatenated result is 4d-dimension, ... ?
		- 
	- why non-linearity
		- intuition:  in LM and many other tasks, the relationship between the input and the output is highly complex and non-linear
		- without non-linearity, you can only model linear relationships. if just stack linear layer together, it equivalent to the product of the different weight matrices. does not gain any ...?
	- ReLU (rectified linear unit): 
		- all negative values are squashed into 0\
		- all positive values are preserved
		- ![[Pasted image 20260223095612.png]]
		- as there is not negative value, causing the dead neuron issue. 
		- 
	
	- tanh ()
			- bounded by -1 - 1
			- ![[Pasted image 20260223095708.png]]
			- when input value gets too much, the result get too close to 1 and -1, causing the vanishing gradient issue
- comparing fixed window NLM to n-gram model
	- pros:
		- storage: model size scale linearly with n instead of exponentially like ngram v ** n
		- reduced sparsity problem
	- cons:
		- hard to interpret
		- still consider fixed prefix window making it impossible to handle long-range dependencies
		- does not share weights between different positions in the prefix
			- eg: my favorite llm is.       vs.    my favorite llm really is.
			- the next words should be similar, but the hidden layer Wz , the W is related to a certain position, being treated differently instead of being the same ??
- recurrent neural networks (RNN):
	- share weight parameters
	- can handle long sequence
	- doing a sequential composition, once word at a time. 
		- when compute the embedding for the first word, use hidden layer, the result will be used when compute the embedding for the 2nd word, same for compute the 3rd 
		- visualization using example ????
		- formula: ????
			- ![[Pasted image 20260223185143.png]]


High level training overview:
- NLM contain trainable parameters
	- all the parameters is called as Data  
		- formular: ????
		- ![[Pasted image 20260223185431.png]]
	- the weight are initalized randomly
	- trained to better predict next word on a training dataset
	- define a loss function: tell us how bad we are doing at predicting the next word
		- formular: ???
		- ![[Pasted image 20260223185602.png]]
		- negative log probability of correct next word in training dataset
	- given L() ??, we compute the gradient of L with respect of gradient ??
		- gradient provides direction of steepest ascent
		- take a step to the negative gradient, 
		- [[Day 3 - Neural language models]]    -- section ### 7.2 Gradient Descent
