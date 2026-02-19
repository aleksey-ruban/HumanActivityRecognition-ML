package org.example;

import org.example.classifier.ActivityClass;
import org.example.classifier.ActivityClassifier;
import org.example.embedding.TextEmbedder;

import java.util.Scanner;

public class Main {

    public static void main(String[] args) throws Exception {

        String tokenizerPath = "multilingualE5base/tokenizer.json";
        String modelPath = "multilingualE5base/model_O4.onnx";
        String classifierPath = "activityClassifier/activity_classifier.onnx";

        try (TextEmbedder embedder = new TextEmbedder(tokenizerPath, modelPath);
             ActivityClassifier classifier = new ActivityClassifier(classifierPath);
             Scanner scanner = new Scanner(System.in)) {

            System.out.println("Activity classifier ready.");
            System.out.println("Type text and press Enter (Ctrl+C to exit)");
            System.out.println("------------------------------------------");

            while (true) {

                System.out.print("> ");
                String input = scanner.nextLine().trim();

                if (input.isEmpty()) {
                    continue;
                }

                String formatted = "query: " + input;

                float[] embedding = embedder.embed(formatted);

                int labelId = classifier.predict(embedding);
                ActivityClass activityClass = ActivityClass.fromId(labelId);

                System.out.println("Class ID: " + labelId);
                System.out.println("Class: " + activityClass.getLabel());
                System.out.println();
            }
        }
    }
}