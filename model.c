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
void printArri(int n, int* arr)
{
	for (int i = 0; i < n; i++)
	{
    printf("%d ", arr[i]);
	}
  printf("\n");
}
void printArr(int n, float* arr)
{
	for (int i = 0; i < n; i++)
	{
    printf("%f ", arr[i]);
	}
  printf("\n");
}

void add(int len, float* a, float* b, float* c){
  for (int i=0;i<len;i++) {
    c[i] = a[i]+b[i];
  }
}
void zero(int len, float* arr) {for (int i = 0; i<len; i++) arr[i] = 0;}
void setZero() 
{
  for (int i = 0; i < totalB+topology[0]; i++){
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
  srand(14);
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
  int neuronIndex = inputDim; //curent neuron calcing
  int weightIndex = 0;
  int prevLayerIndex = 0;
	for (int i = 1; i < depth; i++)
	{
		for (int j = 0; j < topology[i]; j++, neuronIndex++)
		{
      for (int k = 0; k < topology[i-1]; k++){
        neurons[neuronIndex] += weights[weightIndex++]*neurons[prevLayerIndex+k];
      }
      neurons[neuronIndex] = ReLU(neurons[neuronIndex]+biases[neuronIndex-inputDim]);
		}
    prevLayerIndex += topology[i-1];
	}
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
float dMSE(float output, float target){
  return 2*(output-target);
}
float MSE(float output, float target){
  return (float)pow(target-output, 2);
}
float* cost(int outputDim, float* output, float* target, float* c){
  // float* c = malloc(sizeof(float)*outputDim);
  for (int i=0;i<outputDim;i++) {
    c[i] = MSE(output[i], target[i]);
  }
}
float* dcost(int outputDim, float* output, float* target, float* c){
  // float* c = malloc(sizeof(float)*outputDim);
  for (int i=0;i<outputDim;i++) {
    c[i] = dMSE(output[i], target[i]);
  }
}
void printModel(){
  printf("\n\nweights: \n");
  printArr(totalW, weights);
  printf("biases: \n");
  printArr(totalB, biases);
  printf("neurons: \n");
  printArr(totalN, neurons);
}	
void backPropSGD(int batchSize, float* targets, float* inputs, float eta) { //aplll
  int inputDim = topology[0];
  int outputDim = topology[depth-1];
  int neuronIndex = 0;
  int weightIndex = totalW-1;
  int nextLayerIndex = 0;
  for (int n=0;n<batchSize;n++) {
    float* outputs = predict(&inputs[n*inputDim]);
    float* dW = malloc(sizeof(float)*(totalW));
    float* dB = malloc(sizeof(float)*(totalB));
    float* d = malloc(sizeof(float)*(totalB));
    neuronIndex = 0;
    weightIndex = totalW-1;
    nextLayerIndex = 0;
    zero(totalB, d);
    float tempD[outputDim]; // delta for last layer of neurons
    zero(outputDim, tempD);
    for (int i = depth-1;i>0;i--) {
      for (int j = 0;j < topology[i];j++) {
        if (i == depth-2 && j == 0) for (int k = outputDim;k-->0;) {d[k] += tempD[k];}
        for (int k=0;k<topology[i+1==depth?depth-1:i+1];k++) {
          if (i == depth-1){// at output layer, compute cost based delta
            tempD[k] += dMSE(outputs[k], targets[n*outputDim+k])*dReLU(outputs[k]);
            continue;
          } 
          d[neuronIndex] += d[k+nextLayerIndex]*weights[weightIndex-k*topology[i]-j]*dReLU(neurons[totalB+inputDim-neuronIndex-1]);
        }
        neuronIndex++;
      }
      nextLayerIndex += i==depth-1 ? 0:topology[i+1];
      weightIndex -= i==depth-1 ? 0:topology[i+1]*topology[i];
    }
    printf("topology: \n");
    printArri(depth, topology);
    printModel();
    printf("d:\n");
    printArr(totalB, d);
    free(outputs);
    free(d);
    free(dB);
    free(dW);
    neuronIndex = 0;
  }
 }
// 	float trainingExs = 0;
// 	float eta = .005;
// 	//float alpha =  .2;


int main()
{
	int EPOCHS = 100;
	const int batchSize = 15;
	float* input = malloc(sizeof(float)*topology[0]);
  for (int i = 0;i<topology[0];i++) {
    input[i] = rando();
  }
	float target[batchSize];
	float X[8] = {0.0,0.0,0.0,1.0,1.0,0.0,1.0,1.0};
	float XOR[4] = {0.0,1.0,1.0,0.0};
  totalN = totalB + topology[0];
  initialize(topology, depth, &weights, &biases, &neurons);
  totalN = totalB + topology[0];
  printf("\n");
  randomize(topology, depth);
  // printArr(totalW, weights);
  // printArr(totalB, biases);
  // printModel();
  float bits[] = {0.0, 1.0};
  forwardProp(topology, depth, bits);
  float *output = predict(input);
  // printf("Result: \n");
  // printArr(totalN, neurons);
  // printf("Output (%f error): \n", MSE(output[0], 1));
  // printArr(topology[depth-1],output);
  // printf("Cost (%f error): \n", MSE(output[0], 1));
  backPropSGD(2, XOR, X, 0.01);
  free(input);
  free(output);
  free(weights);
  free(biases);
  free(neurons);

	return 0;
}
