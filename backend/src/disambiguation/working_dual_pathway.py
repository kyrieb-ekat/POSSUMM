#!/usr/bin/env python3
"""
Simple working_dual_pathway.py for disambiguation API
Creates the dual pathway model architecture needed for loading weights.
"""

import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Concatenate, Input
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2

def create_dual_pathway_model(
    architecture="resnet50",
    use_features=True,
    num_features=6,
    num_classes=4,
    input_shape=(224, 224, 3),
    dropout_rate=0.3
):
    """
    Create dual pathway model architecture.
    Compatible with your trained models.
    """
    print(f"🔧 Creating {architecture} dual-pathway model...")
    print(f"   Use features: {use_features}")
    print(f"   Num features: {num_features}")
    print(f"   Num classes: {num_classes}")
    
    # Document pathway (image CNN)
    image_input = Input(shape=input_shape, name="image_input")
    
    # Use ResNet50 backbone
    backbone = ResNet50(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_tensor=image_input
    )
    
    # Freeze backbone initially
    backbone.trainable = True  # Allow fine-tuning
    
    document_features = backbone.output
    
    # Add document processing layers
    document_features = Dense(
        512,
        activation="relu",
        kernel_regularizer=l2(0.001),
        name="document_dense_1"
    )(document_features)
    document_features = BatchNormalization(name="document_bn_1")(document_features)
    document_features = Dropout(dropout_rate, name="document_dropout_1")(document_features)
    
    document_features = Dense(
        256,
        activation="relu",
        kernel_regularizer=l2(0.001),
        name="document_dense_2"
    )(document_features)
    document_features = BatchNormalization(name="document_bn_2")(document_features)
    document_features = Dropout(dropout_rate, name="document_dropout_2")(document_features)
    
    if use_features and num_features > 0:
        # Feature pathway (paleographic features)
        feature_input = Input(shape=(num_features,), name="feature_input")
        
        feature_features = Dense(
            32,
            activation="relu",
            kernel_regularizer=l2(0.001),
            name="feature_dense_1"
        )(feature_input)
        feature_features = BatchNormalization(name="feature_bn_1")(feature_features)
        feature_features = Dropout(dropout_rate, name="feature_dropout_1")(feature_features)
        
        feature_features = Dense(
            16,
            activation="relu",
            kernel_regularizer=l2(0.001),
            name="feature_dense_2"
        )(feature_features)
        feature_features = BatchNormalization(name="feature_bn_2")(feature_features)
        feature_features = Dropout(dropout_rate, name="feature_dropout_2")(feature_features)
        
        # Fusion layer
        fused_features = Concatenate(name="fusion_layer")([document_features, feature_features])
        
        # Add fusion processing
        fused_features = Dense(
            128,
            activation="relu",
            kernel_regularizer=l2(0.001),
            name="fusion_dense"
        )(fused_features)
        fused_features = BatchNormalization(name="fusion_bn")(fused_features)
        fused_features = Dropout(dropout_rate, name="fusion_dropout")(fused_features)
        
        model_inputs = [image_input, feature_input]
        print("  Using dual pathway (image + features)")
        
    else:
        # Single pathway (image only)
        fused_features = Dense(
            256,
            activation="relu",
            kernel_regularizer=l2(0.001),
            name="single_pathway_dense"
        )(document_features)
        fused_features = BatchNormalization(name="single_pathway_bn")(fused_features)
        fused_features = Dropout(dropout_rate, name="single_pathway_dropout")(fused_features)
        
        model_inputs = image_input
        print("  Using single document pathway")
    
    # Final classification layers
    classification_features = Dense(
        64,
        activation="relu",
        kernel_regularizer=l2(0.001),
        name="classification_dense_1"
    )(fused_features)
    classification_features = BatchNormalization(name="classification_bn_1")(classification_features)
    classification_features = Dropout(dropout_rate, name="classification_dropout_1")(classification_features)
    
    classification_features = Dense(
        32,
        activation="relu",
        kernel_regularizer=l2(0.001),
        name="classification_dense_2"
    )(classification_features)
    classification_features = BatchNormalization(name="classification_bn_2")(classification_features)
    classification_features = Dropout(dropout_rate / 2, name="classification_dropout_2")(classification_features)
    
    # Final output layer
    predictions = Dense(num_classes, activation="softmax", name="predictions")(classification_features)
    
    # Create the complete model
    model = Model(
        inputs=model_inputs,
        outputs=predictions,
        name="working_dual_pathway_classifier"
    )
    
    print(f"✅ Model created successfully!")
    print(f"Total parameters: {model.count_params():,}")
    
    return model

if __name__ == "__main__":
    # Test the model
    print("Testing working dual-pathway model...")
    
    model = create_dual_pathway_model(use_features=True, num_classes=4)
    
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy", 
        metrics=["accuracy"]
    )
    
    print("✅ Model compilation successful!")