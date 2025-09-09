#include <EloquentTinyML.h>
#include "drugs_model_esp32Bindu87.h"  // Include the quantized model header file

#define NUMBER_OF_INPUTS 5
#define NUMBER_OF_OUTPUTS 5
#define TENSOR_ARENA_SIZE 10 * 1024  // Adjust tensor arena size to 10 KB for better performance

Eloquent::TinyML::TfLite<NUMBER_OF_INPUTS, NUMBER_OF_OUTPUTS, TENSOR_ARENA_SIZE> ml;

// Array of drug names corresponding to each output index
const char* drugNames[NUMBER_OF_OUTPUTS] = {"DrugY", "drugA", "drugB", "drugC", "drugX"};

float fResult[NUMBER_OF_OUTPUTS] = {0};  // Declare the result array globally

void setup() {
    Serial.begin(115200);
    ml.begin(drugs_model_esp32Bindu);  // Load the quantized model
}

void loop() {
    // Example inputs based on the actual dataset with 6 input features
    float input1[] = {1.0f, 2.0f, 0.0f, 2.0f, 1.0f}; // Row 41: DrugX 
    
    float input2[] = {1.0f, 1.0f, 0.0f,0.0f,2.0f}; // Row 1:drugC 
  

    float input3[] = {1.0f, 1.0f, 0.0f, 0.0f, 1.0f}; // Row 4:drugC
    
    float input4[] = {1.0f, 2.0f, 0.0f, 2.0f,3.0f}; // Row 97:drugY 
    

    float input5[] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f}; // Row 112:DrugA 
    

    float input6[] = {1.0f,0.0f,0.0f,0.0f,2.0f}; // Row 87: drugB

   

    // Run prediction for each input and print the predicted drug
    predictAndDisplay(input1, "input1");
    predictAndDisplay(input2, "input2");
    predictAndDisplay(input3, "input3");
    predictAndDisplay(input4, "input4");
    predictAndDisplay(input5, "input5");
    predictAndDisplay(input6, "input6");
    

    delay(5000); // 5 seconds delay
}


// Function to clear the fResult array
void initfResult(float *fResult) {
    for (int i = 0; i < NUMBER_OF_OUTPUTS; i++) {
        fResult[i] = 0.0f;
    }
}

// Function to predict and display the drug name
void predictAndDisplay(float* input, const char* expectedDrug) {
    initfResult(fResult);
    ml.predict(input, fResult);

    // Find the index with the highest score
    int maxIndex = 0;
    for (int i = 1; i < NUMBER_OF_OUTPUTS; i++) {
        if (fResult[i] > fResult[maxIndex]) {
            maxIndex = i;
        }
    }

    Serial.print("\nPredicted drug for ");
    Serial.print(expectedDrug);
    Serial.print(" is: ");
    Serial.println(drugNames[maxIndex]);
}
