import numpy as np
import re
from test_model import encoder_model, decoder_model, num_decoder_tokens, num_encoder_tokens, input_features_dict, target_features_dict, reverse_target_features_dict, max_decoder_seq_length, max_encoder_seq_length

class ChatBot:

    negative_commands = ["no", "nah", "not today", "negative"]

    exit_commands = ["exit", "stop", "quit"]
    
    def start_chat(self):
        print("Hello")
        response = input("Would you like to chat? ")
        if response in self.negative_commands:
            return
        while True:
            user_input = input("You: ")
            if user_input in self.exit_commands:
                print("Bye!")
                break
            print(f"Bot: {self.generate_response(user_input)}")
    
    def make_exit(self, user_input):
        if user_input in exit_commands:
            return True
        else:
            return False
        
    def string_to_matrix(self, user_input):
        tokens = re.findall(r"[\w']+|[^\s\w]", user_input)
        user_input_matrix = np.zeros(
            (1, max_encoder_seq_length, num_encoder_tokens),
            dtype='float32')
        for timestep, token in enumerate(tokens):
            if token in input_features_dict:
                user_input_matrix[0, timestep, input_features_dict[token]] = 1.
        return user_input_matrix

    def generate_response(self, user_input):
                # Encode the input as state vectors.
        user_input = self.string_to_matrix(user_input)
        states_value = encoder_model.predict(user_input)

        # Generate empty target sequence of length 1.
        target_seq = np.zeros((1, 1, num_decoder_tokens))
        # Populate the first token of target sequence with the start token.
        target_seq[0, 0, target_features_dict['<START>']] = 1.

        # Sampling loop for a batch of sequences
        # (to simplify, here we assume a batch of size 1).
        decoded_sentence = ''

        stop_condition = False
        while not stop_condition:
            # Run the decoder model to get possible 
            # output tokens (with probabilities) & states
            output_tokens, hidden_state, cell_state = decoder_model.predict(
            [target_seq] + states_value)

            # Choose token with highest probability
            sampled_token_index = np.argmax(output_tokens[0, -1, :])
            sampled_token = reverse_target_features_dict[sampled_token_index]
            decoded_sentence += " " + sampled_token

            # Exit condition: either hit max length
            # or find stop token.
            if (sampled_token == '<END>' or len(decoded_sentence) > max_decoder_seq_length):
                stop_condition = True

            # Update the target sequence (of length 1).
            target_seq = np.zeros((1, 1, num_decoder_tokens))
            target_seq[0, 0, sampled_token_index] = 1.

            # Update states
            states_value = [hidden_state, cell_state]

        decoded_sentence = decoded_sentence.replace("<START>", "")
        decoded_sentence = decoded_sentence.replace("<END>", "")
        return decoded_sentence


chatbot = ChatBot()
chatbot.start_chat()

