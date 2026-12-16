#include <stdio.h>
#include "time.h"
#include "stdlib.h"
#include <math.h>

int topology[] = {2, 2, 5, 1};
int depth = 4; //length of topology
float* weights;
float* biases;
float* neurons;
int totalW = 0;
int totalB = 0;
int totalN = 0;

void countParameters(int* tw, int* tb){
  for (int i = 1; i < depth; i++){
    *tw += topology[i]*topology[i-1];
    *tb += topology[i];
  } 
}
// add up total amount of weights and biases
// may regret refactoring this code like this in a minute...
float error = 0;
float rando() { return 2*((float)rand()/RAND_MAX)-1; } //[0,1]

float ReLU(float x) {return x>0.0 ? x:0.0;}
float dReLU(float x) {return x>0.0 ? 1.0:0.0;}
void printArr(int n, float* arr)
{
	for (int i = 0; i < n; i++)
	{
    printf("%f ", arr[i]);
	}
  printf("\n");
}

void setZero() 
{
  for (int i = 0; i < totalB; i++){
    neurons[i] = 0.0;
  }
}

int initialize(int* topology, int depth, float** weights, float** biases, float** neurons){
  countParameters(&totalW, &totalB);
  *weights = malloc(sizeof(float) * totalW);
  *biases = malloc(sizeof(float) * totalB);
  *neurons = malloc(sizeof(float)*(totalB + topology[0]));
  setZero();
}
int randomize(int* topology, int depth){
  srand(time(0));
  for (int i = 0 ; i < totalW ; i++){
    weights[i] = rando();
  }
  for (int i = 0 ; i < totalB ; i++){
    biases[i] = rando();
  }
}
void forwardProp(int* topology, int depth, float* input)
{
  setZero();
  // set input layer
  int inputDim = topology[0];
	for (int i = 0; i < inputDim; i++)
	{
		neurons[i] = input[i]; //setting input layer activations
	}
  int neuronIndex = inputDim-1; //curent neuron calcing
  int weightIndex = 0;
  int prevLayerIndex = 0;
	for (int i = 1; i < depth; i++)
	{
		for (int j = 0; j < topology[i]; j++)
		{
      for (int k = 0; k < topology[i-1]; k++){
        neurons[neuronIndex+j] += weights[weightIndex]*neurons[prevLayerIndex];
        weightIndex++;
        prevLayerIndex++;
      }
      neurons[neuronIndex+j] += biases[neuronIndex+j-inputDim];
      neurons[neuronIndex+j] = ReLU(neurons[neuronIndex+j]);
      neuronIndex++;
      prevLayerIndex = 0;
		}
	}
}
void backProp(float* targets, float** inputs, int eta) {
     
 }
float* predict(float* input)
{
  int outputDim = topology[depth-1];
  float* output = malloc(sizeof(float)*outputDim);
  forwardProp(topology, depth, input);
  for (int i = 0;i<outputDim;i++) {
    output[i] = neurons[totalB+topology[0]-i-1];
  }
	return output;
}
// 	float trainingExs = 0;
// 	float eta = .005;
// 	//float alpha =  .2;

float MSE(float output, float target){
  return (float)pow(target-output, 2);
}
void printModel(){
  printf("weights: \n");
  printArr(totalW, weights);
  printf("biases: \n");
  printArr(totalB, biases);
  printf("neurons: \n");
  printArr(totalN, neurons);
}	

int main()
{
	int EPOCHS = 100;
	const int batchSize = 15;
	float* input = malloc(sizeof(float)*topology[0]);
  for (int i = 0;i<topology[0];i++) {
    input[i] = rando();
  }
	float target[batchSize];
	float XOR[12] = {0.0,0.0,0.0,0.0,1.0,1.0,1.0,0.0,1.0,1.0,1.0,0.0};
  totalN = totalB + topology[0];
  initialize(topology, depth, &weights, &biases, &neurons);
  totalN = totalB + topology[0];
  printf("W: %d, B: %d\n", totalW, totalB);
  printArr(totalW, weights);
  printArr(totalB, biases);
  randomize(topology, depth);
  // printModel();
  float bits[] = {0.0, 1.0};
  forwardProp(topology, depth, bits);
  float *output = predict(input);
  printf("Result: \n");
  printArr(totalN, neurons);
  printf("Output (%f error): \n", MSE(output[0], 1));
  printArr(topology[depth-1],output);
  free(input);
  free(output);
  free(weights);
  free(biases);
  free(neurons);

	return 0;
}
